"""OLD VERSION of the Gradio UI (kept for reference). The FINAL, professional UI is app.py.
(The pure original, before the v1 and clear-all buttons were added, is app_original.py.)

This is the plain interface as it was before the redesign: three admin buttons in a row,
a simple chat box, and Markdown status lines for the guardrails and token usage.

Run it with:   .venv/bin/python app_classic.py
Run only ONE of app.py / app_classic.py at a time: both use the same chroma_db/ folder and
two processes sharing it can crash each other when one re-indexes or clears the DB.

Each browser session gets its own chat history (LangChain InMemoryChatMessageHistory,
kept in rag.py). The page shows what the guardrails did and how many tokens each
answer cost, so the token savings are visible.
"""
import uuid

import gradio as gr

import rag
from ingest import clear_database, current_version, index_version

LABELS = {"v1": "v1 (old - Beng_old.html)", "v2": "v2 (new - Beng_new.html)"}


def status_text() -> str:
    v = current_version()
    return f"**RAG DB currently holds:** {LABELS.get(v, 'EMPTY')}"


def ensure_initial_index() -> str:
    if current_version() is None:
        index_version("v1")  # start with the old data
    return status_text()


def guard_report(result: dict) -> str:
    """Human-readable summary of what each guardrail did for this question."""
    gi, go, rg = result["input_guard"], result["output_guard"], result.get("relevance_guard")
    if not gi.allowed:
        return f"🛡️ **Input guardrail: BLOCKED** (`{gi.reason}`). No retrieval, no LLM call."
    lines = ["🛡️ **Input guardrail:** passed" + (f" (actions: {', '.join(gi.flags)})" if gi.flags else "")]
    if rg is not None and not rg.allowed:
        lines.append(f"⏭️ **Relevance gate: LLM skipped** (`{rg.reason}`). Nothing in the knowledge base matches.")
    elif go is None:
        lines.append("**Output guardrail:** not run (no LLM call)")
    elif not go.allowed:
        lines.append(f"🚫 **Output guardrail: REPLACED the LLM answer** (`{go.reason}`). "
                     "The model's draft was not backed by the knowledge base.")
    else:
        lines.append("**Output guardrail:** passed" + (f" (actions: {', '.join(go.flags)})" if go.flags else ""))
    return "  \n".join(lines)


def new_totals() -> dict:
    return {"questions": 0, "llm_calls": 0, "skipped": 0, "cache_hits": 0, "input": 0, "output": 0, "saved": 0}


def token_report(result: dict, totals: dict) -> str:
    """Token cost of this answer, plus running totals for the session."""
    u = result["usage"]
    totals["questions"] += 1
    if not result["llm_called"]:
        totals["skipped"] += 1
        this = "⏭️ **Tokens this answer: 0** (LLM not called)"
    elif u["cache_hit"]:
        totals["llm_calls"] += 1
        totals["cache_hits"] += 1
        totals["saved"] += u["saved"]
        this = f"⚡ **Tokens this answer: 0** (cache hit, saved {u['saved']})"
    else:
        totals["llm_calls"] += 1
        totals["input"] += u["input"]
        totals["output"] += u["output"]
        this = (f"**Tokens this answer:** {u['input']} in + {u['output']} out "
                f"({u['reasoning']} reasoning) · {len(result['docs'])} chunks · "
                f"{result['history_sent']} history messages")
    return (f"{this}  \n**Session:** {totals['input'] + totals['output']} tokens over {totals['questions']} questions "
            f"({totals['skipped']} skipped, {totals['cache_hits']} cache hits, {totals['saved']} tokens saved by cache)")


def chat(message, history, session_id, totals):
    history = history + [{"role": "user", "content": message}]
    try:
        result = rag.answer_detailed(message, session_id)
        text, docs = result["text"], result["docs"]
        report, tokens = guard_report(result), token_report(result, totals)
    except Exception as e:  # e.g. missing GROQ_API_KEY
        limit = "429" in str(e) or "rate limit" in str(e).lower()
        text = ("The Groq free-tier token limit has been reached. Please try again later "
                "(questions already answered before are served from the cache and still work)."
                if limit else f"Error: {e}")
        docs, report, tokens = [], "_Guardrails did not run._", ""
    history.append({"role": "assistant", "content": text})
    sources = "\n\n".join(
        f"**[{d.metadata.get('version')} / {d.metadata.get('section')}]** {d.page_content}"
        for d in docs
    ) or "_No chunks retrieved._"
    return history, "", sources, report, tokens, totals


def clear_chat(session_id):
    rag.clear_history(session_id)
    return [], "_Chat history cleared._", ""


def update_embeddings(version: str = "v2"):
    msg = index_version(version)
    rag.clear_history()  # old answers describe the old version, so never reuse them as context
    return f"{msg} Chat history cleared.", status_text()


def update_embeddings_v1():
    return update_embeddings("v1")


def clear_everything():
    """Empty the vector DB and every cache (LLM answer cache, eval cache, chat histories)."""
    msg = f"{clear_database()} {rag.clear_all_caches()}"
    return msg, status_text()


def reset_chat_view():
    return [], "_Chat history cleared._", "_Token usage appears here after each question._"


with gr.Blocks(title="Bangalore RAG Chatbot") as demo:
    gr.Markdown("# Bangalore RAG Chatbot\nAnswers come only from the RAG DB (Chroma).")
    status = gr.Markdown()
    with gr.Row():
        update_v1_btn = gr.Button("Update embeddings (index v1 only)")
        update_btn = gr.Button("Update embeddings in RAG DB (index v2)", variant="primary")
        clear_all_btn = gr.Button("Clear all caches and DB", variant="stop")
    update_msg = gr.Markdown()
    session_id = gr.State(lambda: uuid.uuid4().hex)  # one chat history per browser session
    totals = gr.State(new_totals)
    chatbot = gr.Chatbot(height=380)
    box = gr.Textbox(placeholder="Ask about Bangalore...", show_label=False)
    clear_btn = gr.Button("Clear chat and history", size="sm")
    guard_box = gr.Markdown("_Guardrail activity appears here after each question._")
    token_box = gr.Markdown("_Token usage appears here after each question._")
    with gr.Accordion("Retrieved chunks (proof the answer came from the DB)", open=False):
        sources = gr.Markdown()

    box.submit(chat, [box, chatbot, session_id, totals], [chatbot, box, sources, guard_box, token_box, totals])
    clear_btn.click(clear_chat, [session_id], [chatbot, guard_box, token_box])
    update_btn.click(update_embeddings, None, [update_msg, status]).then(
        reset_chat_view, None, [chatbot, guard_box, token_box])
    update_v1_btn.click(update_embeddings_v1, None, [update_msg, status]).then(
        reset_chat_view, None, [chatbot, guard_box, token_box])
    clear_all_btn.click(clear_everything, None, [update_msg, status]).then(
        reset_chat_view, None, [chatbot, guard_box, token_box])
    demo.load(ensure_initial_index, None, status)

if __name__ == "__main__":
    demo.launch()
