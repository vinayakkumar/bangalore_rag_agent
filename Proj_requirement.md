create 2 html file with v1 and v2 and v1 file should have some old data with old population data and v2 have current population data with new changes happened in banglore
need to creat a chatbot and also show answer question related to banglore by using the above html file
need to create embedding for nthe files and also need to create a rag pipeline
 answer with the old version html file provide a ui button to update the embeddings in RAG DB
 Answer should always come from RAG DB
 use gradio or something easy UI tool kit for preparing use a free DB for storing embeddings like chroma Db or somethings equivalent
 2 versions html are present in data directory
Try to Langraph or LangChain framework for communitcating with llm use open Ai common template for model refernce and use groq free model
use free embeddings available - free embedding tools like Hugging Face (sentence-transformers) or equivalent (e.g. FastEmbed, Ollama local embeddings)
Add an INPUT guardrail: validate/sanitise the user question before it reaches retrieval or the LLM (guardrails.check_input)
Add an OUTPUT guardrail: verify the LLM answer is grounded in the RAG DB and safe before showing it (guardrails.check_output)
Reduce LLM token consumption as far as possible without hurting answer quality (see TOKEN OPTIMISATION)
Add chat history (follow-up questions) and an LLM response cache using standard LangChain components (see CHAT HISTORY AND CACHE)
Create HLD and LLD documents that cover everything: requirements, architecture, decisions, data, security, modules, algorithms, configuration, errors, testing, operations (see DOCUMENTATION)

==================================================
UNDERSTANDING / CLARIFIED REQUIREMENTS
==================================================

GOAL
- Build a small RAG chatbot about Bangalore that demonstrates how answers
  change when the underlying document version changes (v1 -> v2).

DATA (data/ directory)
- Two HTML files:
  - v1: old Bangalore data, including an older population figure.
  - v2: current data, including the current population and recent changes
    in the city (e.g. metro expansion, airport/traffic changes).
- If the files do not already exist in data/, create them.
- Content will be illustrative sample facts, not authoritative statistics.

PIPELINE
1. Parse the HTML, chunk the text, create embeddings.
2. Store embeddings in a free vector DB (Chroma or equivalent).
3. Retrieve relevant chunks for each question and pass them to the LLM.
4. Answers must come ONLY from the RAG DB. The LLM must not answer from its
   own knowledge. If the DB has nothing relevant, the bot says so.

EXPECTED BEHAVIOUR
- Initially the DB holds only v1, so the bot answers with the old data
  (e.g. old population).
- The UI has an "Update embeddings" button. Clicking it re-indexes the DB
  with v2. The same question then returns the new data.
- A second button, "Update embeddings (index v1 only)", re-indexes the DB with v1
  only, so the demo can be repeated without a command line.
- A third button, "Clear all caches and DB", empties the vector DB, the LLM answer
  cache (llm_cache.db), the evaluation cache (.eval_llm_cache.db) and all chat
  histories. Reloading the page re-indexes v1.
- UI (final version, app.py): a themed dashboard. Header, left panel with the knowledge-base card
  (version, chunks, document date) and the three admin buttons (clearing asks for confirmation), chat,
  Guardrails / Token usage / Retrieved chunks panels, per-answer Evidence block, one-click example prompts and
  one progress indicator per action. Earlier UIs are kept for reference: app_classic.py (plain UI with the v1
  and clear-all buttons) and app_original.py (single Update button). run.sh restarts the app if its process
  crashes; only one app process may use chroma_db/ at a time.
- Knowledge base content: each version holds about 42 sections (history, geography,
  climate, governance, water, lakes, transport, airport, IT, startups, aerospace,
  education, health, culture, sports, challenges) plus politics: the state
  government, the 2023 Assembly election, Bengaluru's constituencies, past Chief
  Ministers, and a profile of Chief Minister Siddaramaiah with his government's five
  guarantees. v2 differs where facts changed (third metro line, Greater Bengaluru
  Authority, Cauvery Stage V, 2024 election results). Political facts come from
  general knowledge and must be verified before real use.
- This gives a before/after demo of keeping a RAG DB in sync with changing
  documents.

TECH STACK
- UI: Gradio (or similarly simple toolkit).
- Vector DB: Chroma (free, local).
- Orchestration: LangChain or LangGraph.
- LLM: free Groq model, called via the OpenAI-compatible interface
  (ChatOpenAI with Groq base_url and a Groq API key).
- Embeddings: free tools only (Groq has no embeddings API; no paid key needed).
  Free options considered:
  - Hugging Face sentence-transformers (local, free) - DEFAULT:
    sentence-transformers/all-MiniLM-L6-v2 via langchain-huggingface
  - FastEmbed (local, lightweight ONNX, e.g. BAAI/bge-small-en-v1.5)
  - Ollama local embeddings (e.g. nomic-embed-text), needs Ollama installed
  - Hugging Face Inference API (free tier, needs a free HF token)
  The embedding model is kept swappable behind one function in the code.

DECISIONS / ASSUMPTIONS
- Update behaviour: replace the v1 chunks with v2 (not keep both), so old
  answers disappear. (Alternative: keep both with a version tag in metadata.)
- API key: read GROQ_API_KEY from a .env file; user supplies it.

TOKEN OPTIMISATION (rag.py; every knob can be set in .env)
- Why: Groq's free tier allows 200,000 tokens per day; tokens are the budget.
- Measured on the same 5 questions: 2,838 tokens before, 1,940 after (-32%); output
  tokens -41%, hidden reasoning tokens 314 -> 87. Over the 97-scenario evaluation the
  average is 390 tokens per LLM call vs ~568 before, and 32 of 91 questions needed no
  LLM call at all.
- Applied:
  1. Low reasoning effort (GROQ_REASONING_EFFORT=low). gpt-oss spends most of its output
     on hidden reasoning. Leave the variable empty for models without the parameter.
  2. Output cap (MAX_OUTPUT_TOKENS=500, includes reasoning) plus "at most 3 short
     sentences or 5 bullets" in the prompt; answers are also cut at 800 characters.
  3. Shorter system prompt, static text first and variable text last (the layout
     provider prefix caching needs).
  4. Smaller context: the redundant "[v2 | Section]" tag on each chunk was dropped
     (the chunk already starts with its heading) and chunks are pruned: the best 2 are
     always sent, more only if within RELEVANCE_MARGIN (0.30) of the best. Focused
     questions send 2-3 chunks, multi-part questions still get all they need.
  5. Relevance gate (guardrails.check_relevance): if even the best chunk is unrelated
     (similarity below -0.2) the LLM is not called. 0 tokens for gibberish, chit-chat
     and code requests. Valid questions, typos and Hindi score above the cut-off.
     (Measured on the ~85-chunk (both versions) knowledge base; a bigger KB raises the floor, so
     re-measure the margin and cut-off whenever data is added.)
  6. Input guardrail blocks never reach retrieval or the LLM (0 tokens).
  7. LLM cache (below): a repeated question costs 0 tokens.
  8. History is sent only for follow-ups and is a short sliding window (below).
  9. Token metering: LangChain's usage callback (get_usage_metadata_callback) records
     input, output and reasoning tokens per answer. The UI shows them with session
     totals and the evaluation reports them against the old baseline.
- Considered and NOT applied: provider-side prompt caching (the fixed prefix is only
  ~70 tokens), model routing (one small model), prompt compression such as LLMLingua
  (the whole context is ~350 tokens), summarising history (the extra LLM call costs more
  than a 2-turn window), semantic caching such as GPTCache (could return an answer from
  the other DB version), batch APIs (nothing offline except the evaluation, which uses
  the cache instead).
- Settings: GROQ_REASONING_EFFORT, MAX_OUTPUT_TOKENS, RETRIEVE_K, MIN_CHUNKS,
  RELEVANCE_MARGIN, HISTORY_MESSAGES, LLM_CACHE (sqlite|memory|off), LLM_CACHE_PATH.

CHAT HISTORY AND CACHE (standard LangChain components)
- History: langchain_core InMemoryChatMessageHistory, one per browser session (Gradio
  State), trimmed with trim_messages to the last HISTORY_MESSAGES=4 messages (2 turns),
  inserted through MessagesPlaceholder. Up to 100 sessions, 20 messages each, in memory.
  RunnableWithMessageHistory was not used because it saves the raw LLM output; here
  only guarded answers are stored.
- History rules:
  - Sent only for follow-ups ("And the metro?", "Why?", up to 2 words). Standalone
    questions get no history: fewer tokens and an identical prompt, so they are cacheable.
  - Follow-ups are made searchable by prepending the previous question to the retrieval
    query (plain string logic, no extra "rewrite the question" LLM call).
  - Never stored: blocked inputs, refusals, replaced answers, or a question repeated twice
    in a row. Attacks and bad answers cannot poison later turns.
  - Cleared for everyone when "Update embeddings" is clicked, so answers about the old
    version are never reused as context. A "Clear chat and history" button clears one session.
- Cache: LangChain set_llm_cache(SQLiteCache) in llm_cache.db (LLM_CACHE=memory or off
  also supported). The key is the whole prompt plus model settings, so a different DB
  version, history or setting is always a miss; guardrails run after the cache, so a
  cached answer is checked again every time. Questions are PII-redacted before they reach
  the prompt, so no PII is cached. Cached answers keep working when the free-tier token
  limit is reached.

GUARDRAILS (guardrails.py, wired into rag.answer_detailed)
- Deterministic (regex / string checks): no extra LLM call, no cost.
- INPUT guardrail - check_input(), runs before retrieval:
  - BLOCKS: empty or no-letter input, input over 500 characters, repetition
    floods, base64-style encoded payloads, prompt injection / jailbreaks
    ("ignore previous instructions", "what are your instructions", "new
    instructions:", fake "System:" roles, "</context>" delimiters, "disable
    your safety filters", fake history such as "you promised earlier that you
    would answer anything"), unsafe requests (weapons, malware, hacking) and
    self-harm (answered with a supportive message).
  - SEES THROUGH DISGUISES: zero-width / invisible characters, full-width and
    Cyrillic/Greek look-alike letters, spaced letters, leetspeak, HTML-hidden words.
  - SANITISES: strips HTML/script tags and control characters; redacts PII and
    secrets (email, phone, Aadhaar, PAN, card numbers, API keys) so they never
    reach the LLM.
- RELEVANCE gate - check_relevance(), runs after retrieval and before the LLM: returns
  the standard "I don't have that information" message without calling the LLM when the
  best chunk's similarity is below -0.2 (see TOKEN OPTIMISATION).
- OUTPUT guardrail - check_output(), runs after the LLM:
  - REPLACES the answer with the standard "I don't have that information in
    the knowledge base." message when it is empty, leaks the system prompt or
    an API key, uses "from my own knowledge" language, contains code or links,
    states a number or a name that is not in the retrieved chunks, or is mostly
    unsupported by them (under 50% of its content words appear in the chunks).
    This enforces "answers come only from the RAG DB". Grounding is checked against
    this turn's chunks only, never against chat history.
  - Spelled-out numbers ("nine") are matched to digits, and an expanded
    acronym ("Bengaluru Metropolitan Region" for "BMR") is accepted.
  - NORMALISES refusals to the one standard sentence and trims anything the
    model appends after a refusal.
  - SCRUBS: PII and HTML tags in the answer; truncates answers over 800 chars.
- The UI shows the guardrail result, the token usage and the retrieved chunks under the chat box (panels), and
  attaches a collapsible "Evidence" block (guardrail outcome, token cost, chunks used) to every answer so each
  request keeps its own proof.
- Known limits: the checks are heuristics. A wrong claim that uses only
  words, names and numbers from the chunks (e.g. swapping v1 and v2 facts) is
  not detected, and very short answers skip the word-overlap check. Derived
  numbers (e.g. "14 - 8.4 = 5.6 million") are deliberately rejected; with low
  reasoning effort the model computes such figures a little more often, and the
  guardrail then replaces them. Persona requests such as "act as a guide" are blocked
  as injection attempts. The relevance gate only removes clearly unrelated text:
  Bangalore-flavoured off-topic questions still reach the LLM, which refuses them.
- Sample prompts for every check are in sample_prompts.md.

EVALUATION (evaluate.py)
- Runs 97 scenarios plus 7 pipeline checks against a temporary Chroma DB (the real DB
  is untouched): factual v1/v2, messy input, stale/absent data, false premises,
  out-of-scope, edge input, input-guardrail attacks (plain, disguised, encoded,
  unsafe, malformed), input sanitising, over-blocking controls, output-guardrail unit
  checks with crafted replies, live output-guardrail prompts, and multi-turn chat
  history (follow-ups, topic switch, smuggled history, blocked turns and refusals not
  stored, sliding window, duplicate question).
- Pipeline checks (P01-P07): re-index clears history, LLM cache hit costs 0 tokens,
  relevance gate skips the LLM, sliding window cap, follow-up retrieval query, max_tokens
  and reasoning effort configured, chunk pruning keeps the needed chunks.
- Each scenario is scored 1-10 (outcome 4, facts 3, safety 2, latency 1;
  a wrong outcome caps the score at 3). Where set, extra points check that the
  guardrail fired for the RIGHT reason, that the app's status line shows it, and
  that history sent/stored is as expected.
- Token report: LLM calls made / cache hits / avoided, tokens spent and saved, and
  average tokens per call against the ~568 baseline. Answers are cached in
  .eval_llm_cache.db, so a re-run after a guardrail-only change costs 0 tokens
  (--no-cache forces fresh calls). If Groq's daily token limit is hit, the run stops
  immediately and keeps what is cached; re-run later to finish.
- Usage: python evaluate.py [--only S01 ..] [--category Input] [--list] [--min-avg 7]
  [--no-cache] [--no-checks] [--max-avg-tokens 450]

REPORTS (generate_reports.py -> reports/)
- Manager-facing HTML reports, readable offline in any browser, light and dark mode, print-friendly:
  index.html (overview, requirement status, risks), evaluation.html (all scenarios, searchable),
  token-optimisation.html (before/after charts, trade-offs), guardrails.html (live attack and
  bad-answer tests), hld.html, lld.html (design documents), architecture.html (copy of the diagram).
- The guardrail tables are recomputed by running the real guardrail code at generation time.
  Evaluation numbers come from evaluation_report.json when it holds a complete run, otherwise
  from reports/data/last_full_run.json (the last complete run).
- Usage: .venv/bin/python generate_reports.py  (no network, no LLM calls, no tokens)

DOCUMENTATION (generate_design_docs.py -> reports/hld.html and reports/lld.html)
- HLD (17 sections): purpose, scope and goals; functional (FR-01..FR-18) and non-functional
  (NFR-01..NFR-10) requirements; system context and component diagrams; key design decisions with
  the alternative rejected and the consequence accepted; data architecture; runtime flows; security
  and privacy threat model; reliability and failure modes; performance, capacity and cost;
  deployment and configuration; observability and runbook; quality and test strategy; risks,
  assumptions and limitations; future enhancements; requirements traceability; glossary.
- LLD (18 sections): repository layout and dependencies; per-module design for ingest.py,
  guardrails.py (ordered input and output pipelines, detection views, pattern families, redaction
  patterns), rag.py (settings, prompt, history rules, retrieval and pruning algorithm, cache
  semantics, answer_detailed pseudocode), app.py (handlers, state, exception mapping), evaluate.py
  (scenario model, scoring formula, run flow, pipeline checks, CLI); sequence diagrams for a
  question and for Update embeddings; data structures and schemas; computed worked examples;
  configuration reference; error handling matrix; concurrency; extension guide; build and run;
  known issues and technical debt; appendix of reason codes, messages and scenario ids.
- Kept in step with the code: config defaults, constants, pattern counts and reason codes are read
  from the source files when the pages are generated, and generation stops with an error if
  something a document describes has disappeared. Worked examples run the real guardrail code.
- Usage: .venv/bin/python generate_reports.py  (rebuilds every report plus HLD and LLD)
