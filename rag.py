"""RAG chain (LangChain), built to spend as few LLM tokens as possible.

    input guardrail
      -> follow-up? then history-aware retrieval query + trimmed history (no extra LLM call)
      -> Chroma search, keep only the chunks that matter
      -> relevance gate            (unrelated question -> LLM skipped, 0 tokens)
      -> prompt = static system + trimmed chat history + context + question
      -> Groq LLM  (LangChain LLM cache, low reasoning effort, max_tokens cap)
      -> output guardrail
      -> save the turn to chat history (only if it was a real, guarded answer)

Groq is called through its OpenAI-compatible endpoint using ChatOpenAI.
Every knob below can be overridden from the environment / .env file.
"""
import functools
import os
import re
from collections import OrderedDict
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.cache import InMemoryCache, SQLiteCache
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.globals import get_llm_cache, set_llm_cache
from langchain_core.messages import trim_messages
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from guardrails import NO_ANSWER, check_input, check_output, check_relevance
from ingest import get_vectorstore

load_dotenv()

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

# ---- token-saving settings -------------------------------------------------
# gpt-oss models spend most of their output on hidden reasoning; "low" cut it ~70%.
# Set GROQ_REASONING_EFFORT= (empty) for models that do not support the parameter.
REASONING_EFFORT = os.getenv("GROQ_REASONING_EFFORT", "low")
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "500"))  # includes reasoning tokens
RETRIEVE_K = int(os.getenv("RETRIEVE_K", "4"))  # candidates fetched from Chroma
MIN_CHUNKS = int(os.getenv("MIN_CHUNKS", "2"))  # always send at least this many
RELEVANCE_MARGIN = float(os.getenv("RELEVANCE_MARGIN", "0.30"))  # keep extras within this of the best
HISTORY_MESSAGES = int(os.getenv("HISTORY_MESSAGES", "4"))  # last N messages (2 turns) sent to the LLM; 0 = off
MAX_STORED_MESSAGES = 20  # per-session cap on what is kept in memory
MAX_SESSIONS = 100  # oldest sessions are dropped beyond this

SYSTEM = (
    "Bangalore (Bengaluru) assistant. Answer ONLY using the context. "
    "Never use outside knowledge. If the context lacks the answer, reply exactly: "
    f'"{NO_ANSWER}" Reply in at most 3 short sentences or 5 bullets.'
)
# Static text first, variable text last (best layout for provider prefix caching).
PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM),
        MessagesPlaceholder("history"),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)


# --------------------------------------------------------------------------
# LLM + cache
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent


def configure_cache(mode: str | None = None, path: str | None = None) -> str:
    """Install LangChain's global LLM cache. mode: sqlite (default) | memory | off.

    The cache key is the full prompt (system + history + context + question) plus the
    model settings, so a different DB version, history or setting is always a miss.
    """
    mode = (mode or os.getenv("LLM_CACHE", "sqlite")).lower()
    if mode == "off":
        set_llm_cache(None)
    elif mode == "memory":
        set_llm_cache(InMemoryCache())
    else:
        mode = "sqlite"
        set_llm_cache(SQLiteCache(database_path=path or os.getenv("LLM_CACHE_PATH", str(BASE_DIR / "llm_cache.db"))))
    return mode


configure_cache()

EVAL_CACHE_PATH = BASE_DIR / ".eval_llm_cache.db"


def clear_all_caches() -> str:
    """Empty every cache: the live LLM answer cache, the evaluation cache file and all chat histories."""
    cleared = []
    cache = get_llm_cache()
    if cache is not None:
        cache.clear()
        cleared.append("LLM answer cache")
    if EVAL_CACHE_PATH.exists():
        SQLiteCache(database_path=str(EVAL_CACHE_PATH)).clear()
        cleared.append("evaluation cache")
    clear_history()
    cleared.append("chat histories")
    return "Cleared: " + ", ".join(cleared) + "."


@functools.lru_cache(maxsize=1)
def get_llm() -> ChatOpenAI:
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to the .env file.")
    extra = {"reasoning_effort": REASONING_EFFORT} if REASONING_EFFORT else {}
    return ChatOpenAI(
        base_url=GROQ_BASE_URL, api_key=key, model=GROQ_MODEL, temperature=0,
        max_tokens=MAX_OUTPUT_TOKENS, **extra,
    )


# --------------------------------------------------------------------------
# Chat history (LangChain InMemoryChatMessageHistory + trim_messages)
# --------------------------------------------------------------------------
_HISTORIES: "OrderedDict[str, InMemoryChatMessageHistory]" = OrderedDict()


def get_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id in _HISTORIES:
        _HISTORIES.move_to_end(session_id)
    else:
        _HISTORIES[session_id] = InMemoryChatMessageHistory()
        while len(_HISTORIES) > MAX_SESSIONS:
            _HISTORIES.popitem(last=False)
    return _HISTORIES[session_id]


def clear_history(session_id: str | None = None) -> None:
    """Forget one session, or every session (done when the DB is re-indexed)."""
    if session_id is None:
        _HISTORIES.clear()
    else:
        _HISTORIES.pop(session_id, None)


def trimmed_history(session_id: str | None) -> list:
    """Sliding window: only the last HISTORY_MESSAGES messages, starting on a user turn."""
    if not session_id or HISTORY_MESSAGES <= 0 or session_id not in _HISTORIES:
        return []
    return trim_messages(
        _HISTORIES[session_id].messages, max_tokens=HISTORY_MESSAGES, token_counter=len,
        strategy="last", start_on="human", include_system=False,
    )


def history_length(session_id: str) -> int:
    h = _HISTORIES.get(session_id)
    return len(h.messages) if h else 0


def remember_turn(session_id: str, question: str, answer_text: str) -> None:
    h = get_history(session_id)
    if h.messages and h.messages[-2:-1] and h.messages[-2].content == question:
        return  # same question asked twice in a row: do not store (and later pay for) a duplicate
    h.add_user_message(question)
    h.add_ai_message(answer_text)
    if len(h.messages) > MAX_STORED_MESSAGES:
        h.messages = h.messages[-MAX_STORED_MESSAGES:]


# --------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------
_FOLLOW_UP_RE = re.compile(
    r"^\W*(and|also|what about|how about|what else|why|so|then|it|its|that|this|those|they|there|more|tell me more)\b",
    re.I,
)


def is_follow_up(question: str) -> bool:
    """Does this question depend on the previous turn ("And the metro?", "Why?")?"""
    return bool(_FOLLOW_UP_RE.match(question)) or len(question.split()) <= 2


def retrieval_query(question: str, history: list) -> str:
    """Make a follow-up like "And the metro?" searchable by prepending the previous question.

    Deterministic string logic instead of the usual extra "rewrite the question" LLM call.
    """
    previous = next((m.content for m in reversed(history) if m.type == "human"), None)
    return f"{previous} {question}" if previous and is_follow_up(question) else question


def retrieve(question: str, k: int = RETRIEVE_K):
    """Plain top-k search (no filtering)."""
    return get_vectorstore().similarity_search(question, k=k)


def retrieve_relevant(query: str, k: int = RETRIEVE_K):
    """Top-k search, then keep only the chunks worth paying tokens for.

    Returns (docs, best_similarity). Always keeps the best MIN_CHUNKS; further chunks
    are kept only if within RELEVANCE_MARGIN of the best one.
    """
    results = get_vectorstore().similarity_search_with_score(query, k=k)
    if not results:
        return [], None
    scored = [(doc, 1 - dist * dist / 2) for doc, dist in results]  # distance -> similarity
    best = scored[0][1]
    docs = [d for i, (d, sim) in enumerate(scored) if i < MIN_CHUNKS or sim >= best - RELEVANCE_MARGIN]
    return docs, best


def format_context(docs) -> str:
    # Each chunk already starts with its heading ("Population: ..."), so no extra tag.
    return "\n\n".join(d.page_content for d in docs)


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
def _usage(by_model: dict) -> dict:
    """Token usage of one LLM call. A cache hit replays the old counts, so report those as `saved`."""
    out = {"input": 0, "output": 0, "reasoning": 0, "cache_hit": False, "saved": 0}
    for u in by_model.values():
        if "total_cost" in u:  # langchain-core zeroes cost on cache hits
            out["cache_hit"] = True
            out["saved"] += u.get("total_tokens", 0)
        else:
            out["input"] += u.get("input_tokens", 0)
            out["output"] += u.get("output_tokens", 0)
            out["reasoning"] += (u.get("output_token_details") or {}).get("reasoning", 0)
    return out


def answer_detailed(question: str, session_id: str | None = None) -> dict:
    """Full pipeline result: text, docs, guardrail outcomes, token usage, history size.

    Pass a session_id to enable chat history; without one every question is stateless.
    """
    result = {
        "text": "", "docs": [], "input_guard": check_input(question), "relevance_guard": None,
        "output_guard": None, "llm_called": False, "history_sent": 0,
        "usage": {"input": 0, "output": 0, "reasoning": 0, "cache_hit": False, "saved": 0},
    }
    in_guard = result["input_guard"]
    if not in_guard.allowed:  # blocked before retrieval / any LLM call
        result["text"] = in_guard.text
        return result

    # History is only sent for follow-ups. Standalone questions get none: fewer tokens,
    # and an identical prompt every time, so the LLM cache can answer repeats for free.
    history = trimmed_history(session_id) if is_follow_up(in_guard.text) else []
    result["history_sent"] = len(history)
    query = retrieval_query(in_guard.text, history)

    docs, best = retrieve_relevant(query)
    result["docs"] = docs
    result["relevance_guard"] = rel = check_relevance(best)
    if not rel.allowed:  # empty DB, or nothing related -> never call the LLM
        result["text"] = rel.text
        return result

    chain = PROMPT | get_llm() | StrOutputParser()
    with get_usage_metadata_callback() as cb:
        raw = chain.invoke(
            {"history": history, "context": format_context(docs), "question": in_guard.text}
        )
    result["llm_called"] = True
    result["usage"] = _usage(cb.usage_metadata)

    result["output_guard"] = out_guard = check_output(raw, docs, query)
    result["text"] = out_guard.text
    # Only genuine guarded answers become history: blocked attacks and refusals are never stored.
    if session_id and out_guard.allowed and out_guard.text != NO_ANSWER:
        remember_turn(session_id, in_guard.text, out_guard.text)
    return result


def answer(question: str, session_id: str | None = None):
    """Returns (answer_text, retrieved_docs). Answers only from the RAG DB."""
    result = answer_detailed(question, session_id)
    return result["text"], result["docs"]
