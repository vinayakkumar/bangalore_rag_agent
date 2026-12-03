# Bangalore RAG Chatbot

A small chatbot that answers questions about Bangalore **only from a vector database** built from two versions of a city profile (v1: 2024, v2: 2026). Click **Update embeddings** and the same question gets the new answer, which shows how to keep an AI assistant in step with changing documents. The web UI is a themed dashboard: knowledge-base panel, chat, guardrail and token panels, and retrieved-chunk proof for every answer.

It also demonstrates how to keep such an assistant **safe** (input and output guardrails), **cheap** (fewer tokens per question, a response cache) and **measurable** (a scored evaluation and generated reports).

| | |
|---|---|
| UI | Gradio 6 (custom theme and CSS) |
| Orchestration | LangChain |
| LLM | Groq free tier (`openai/gpt-oss-20b`) through the OpenAI-compatible `ChatOpenAI` |
| Embeddings | Hugging Face `all-MiniLM-L6-v2`, local and free |
| Vector DB | Chroma, local and persistent |

## Features

- **Answers only from the knowledge base.** Anything not in the retrieved text gets the standard reply: *"I don't have that information in the knowledge base."*
- **Rich knowledge base.** Each version has about 42 sections: history, geography, climate, governance, water, lakes, metro and transport, airport, IT, startups, aerospace, education, health, culture, sports, urban challenges, and **politics** (state government, 2023 election, Bengaluru constituencies, past Chief Ministers) including a profile of **Chief Minister Siddaramaiah** and his government's five guarantees.
- **v1 → v2 demo.** The DB starts with v1. **Update embeddings (index v2)** replaces it with v2; **Update embeddings (index v1 only)** switches back to v1. Both clear every chat history.
- **Clear all caches and DB.** One red button (with a confirm step) empties the vector DB, the LLM answer cache, the evaluation cache and all chat histories (reloading the page re-indexes v1).
- **Input guardrail.** Blocks prompt injection (including disguised attacks), unsafe requests, encoded payloads and malformed input; redacts personal data and secrets before the model sees them.
- **Output guardrail.** Replaces answers that contain numbers or names not in the retrieved text, leak the prompt or a key, contain links or code, or lean on "my own knowledge".
- **Relevance gate.** If nothing retrieved relates to the question, the LLM is not called at all.
- **Chat history for follow-ups** ("And the metro?"), using LangChain `InMemoryChatMessageHistory` and `trim_messages`. Only real, guarded answers are remembered.
- **Response cache** using LangChain `SQLiteCache`. A repeated question costs 0 tokens.
- **Professional UI.** Branded header, a left panel with the knowledge-base status card (version, chunks, document date) and the admin buttons, the chat, and clickable example prompts (city facts, politics, guardrail demos).
- **Token meter and guardrail panels** under the chat. Both stay visible under the chat, together with the **Retrieved chunks** panel (proof the answer came from the DB).
- **Per-answer evidence.** Every answer in the chat carries its own collapsible *Evidence* block (guardrail outcome, token cost, the exact chunks used), so each request keeps its proof and you can compare answers later.
- **Scored evaluation** (97 scenarios and 7 pipeline checks) and **HTML reports** including HLD and LLD.

## Quick start

Requires Python 3.10+ (developed on 3.13) and a free [Groq API key](https://console.groq.com/).

```bash
# 1. create the environment and install dependencies
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. add your key: create a file named .env (or add this line to your existing one)
#    GROQ_API_KEY=your_key_here

# 3. run (./run.sh restarts the app automatically if the process ever crashes)
./run.sh            # or: .venv/bin/python app.py
```

Run **one** copy of the app at a time: two processes sharing `chroma_db/` can crash each other when one re-indexes or clears the DB.

Open the URL Gradio prints (by default http://127.0.0.1:7860).

> **Tip:** if your shell aliases `python` to the system Python, always call `.venv/bin/python` as above. Activating the venv does not override an alias.

The first run downloads the embedding model (about 90 MB) and indexes v1 automatically when the page loads.

### UI versions

| File | Version | Run |
|---|---|---|
| `app.py` | **Final**: themed layout, knowledge-base panel, per-answer evidence | `./run.sh` or `.venv/bin/python app.py` |
| `app_classic.py` | **Old**: the plain UI from before the redesign (same features, simple layout) | `.venv/bin/python app_classic.py` |
| `app_original.py` | **Pure original**: as first delivered, only the single "Update embeddings (index v2)" button, no v1 button and no clear-all | `.venv/bin/python app_original.py` |

Run only one of them at a time (they share `chroma_db/`).

### Using the app

1. Ask: `What is the population of Bangalore?` → about 8.4 million (v1).
2. In the left panel click **Update embeddings (index v2)**.
3. Ask again → about 14 million (v2).
4. Try a follow-up: `And how about the whole metropolitan region?`
5. Try the political data: `Who is the Chief Minister of Karnataka?`, `When and where was Siddaramaiah born?`, `What are the five guarantees of the Karnataka government?`, `Which body replaced the BBMP?` (v2 only).
6. Click **Update embeddings (index v1 only)** to go back to v1 (`Which lines does Namma Metro run?` gives two lines in v1, three in v2).
7. Click **Clear all caches and DB** to empty the vector DB and every cache; ask anything and you get the standard "I don't have that information" until you index a version again.
8. Read the panels under the chat: **Guardrails** (what each of the three stages did), **Token usage** (this answer and the session) and **Retrieved chunks** (proof the answer came from the DB). Expand the **Evidence** line on any answer to see the same proof for that specific request.
9. Use the **Try asking** examples to run the guardrail demos (prompt injection, out-of-scope, calculation, personal data) with one click.

More prompts for every guardrail and token feature are in [sample_prompts.md](sample_prompts.md).

## How it works

```
question
  → input guardrail            blocks attacks / unsafe / malformed input, redacts PII      (0 tokens if blocked)
  → follow-up? add history     previous question joins the search text, last 4 messages join the prompt
  → Chroma search + pruning    best 2 chunks always, more only if close to the best
  → relevance gate             nothing related → standard reply                            (0 tokens)
  → prompt → cache → Groq LLM  low reasoning effort, 500-token cap, exact-match SQLite cache
  → output guardrail           grounded in the chunks? safe? else the standard reply
  → remember the turn          only if it was a real, guarded answer
```

### Architecture at a glance

```
Browser: Gradio UI (app.py)
 ├─ left panel  knowledge-base card · Update (index v1 only) · Update (index v2) · Clear all caches and DB
 ├─ chat        question box · answers, each with a collapsible Evidence block
 └─ panels      Guardrails · Token usage · Retrieved chunks · Try asking
        │ question                                  ▲ answer + evidence (guardrails, tokens, chunks)
        ▼                                           │
 rag.py  answer_detailed() ── guardrails.py: input guardrail · relevance gate · output guardrail
        │                 └── LangChain SQLiteCache (llm_cache.db) · chat history (in memory)
        ├──────────────► Chroma vector DB (chroma_db/, one version at a time)
        └──────────────► Groq LLM (openai/gpt-oss-20b)
                                      ▲
 ingest.py  Data/Beng_old.html (v1) · Data/Beng_new.html (v2)  →  parse → chunk → embed (MiniLM) → write
```

What the admin buttons do:

| Button | Effect |
|---|---|
| Update embeddings (index v1 only) | wipe the DB, index v1, clear every chat history |
| Update embeddings (index v2) | wipe the DB, index v2, clear every chat history |
| Clear all caches and DB (asks to confirm) | empty the DB, the LLM answer cache, the evaluation cache and every chat history; reloading the page re-indexes v1 |

A coloured diagram with the UI layout is in [architecture.html](architecture.html); the full design is in the HLD and LLD (see [Reports and documents](#reports-and-documents)).

## Configuration

Settings are read from `.env` at start-up (restart after changing them).

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | (required) | Groq API key |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Model id |
| `GROQ_REASONING_EFFORT` | `low` | Hidden reasoning effort; leave empty for models without the setting |
| `MAX_OUTPUT_TOKENS` | `500` | Output cap (includes hidden reasoning) |
| `RETRIEVE_K` | `4` | Chunks fetched from Chroma |
| `MIN_CHUNKS` | `2` | Chunks always sent |
| `RELEVANCE_MARGIN` | `0.30` | How close an extra chunk must be to the best |
| `HISTORY_MESSAGES` | `4` | History messages sent for follow-ups; `0` turns history off |
| `LLM_CACHE` | `sqlite` | `sqlite`, `memory` or `off` |
| `LLM_CACHE_PATH` | `llm_cache.db` | SQLite cache file |

## Token usage

Groq's free tier allows 200,000 tokens per day, so tokens are the budget.

- Same 5 questions, before vs after: **2,838 → 1,940 tokens (−32%)**; hidden reasoning 314 → 87.
- Evaluation average: **397 tokens per LLM call** (about 568 before).
- Blocked, unrelated and repeated questions cost **0 tokens**.

Details and trade-offs: `reports/token-optimisation.html`.

## Evaluation

`evaluate.py` runs scenarios through the real pipeline against a **temporary** database (your real `chroma_db/` is untouched) and scores each from 1 to 10 by fixed rules.

```bash
.venv/bin/python evaluate.py                    # everything (re-uses .eval_llm_cache.db)
.venv/bin/python evaluate.py --no-cache         # fresh LLM calls (costs tokens)
.venv/bin/python evaluate.py --category Input   # a subset
.venv/bin/python evaluate.py --only S01 S30     # specific scenarios
.venv/bin/python evaluate.py --list             # list scenarios, run nothing
.venv/bin/python evaluate.py --min-avg 8 --max-avg-tokens 450   # exit 1 on a regression (for CI)
```

Scenarios cover factual questions on v1 and v2, messy input, stale or missing data, false premises, out-of-scope requests, plain and disguised attacks, personal data, over-blocking controls, crafted bad model replies, and multi-turn chat history. Last complete run: **104/104 passed**.

If Groq's daily limit is reached the run stops cleanly, keeps what is cached, and tells you to re-run later.

## Reports and documents

```bash
.venv/bin/python generate_reports.py     # rebuilds everything below (no network, no tokens)
```

Open `reports/index.html` in a browser. All pages work offline, follow light/dark mode and print cleanly.

| Page | Contents |
|---|---|
| `reports/index.html` | Overview, requirement status, risks |
| `reports/evaluation.html` | Scores, categories, every scenario (searchable) |
| `reports/token-optimisation.html` | Before/after charts, what was changed, trade-offs |
| `reports/guardrails.html` | Live attack and bad-answer tests |
| `reports/hld.html` | High-level design |
| `reports/lld.html` | Low-level design |
| `reports/architecture.html` | Architecture diagram |

## Project structure

```
app.py                  Gradio UI, FINAL (themed layout: knowledge-base panel, chat, guardrail and token panels, per-answer evidence)
run.sh                  launcher that restarts app.py if it crashes
app_classic.py          OLD plain UI, kept for reference (the final UI is app.py)
app_original.py         PURE ORIGINAL UI (single Update button), kept for reference
rag.py                  RAG pipeline, settings, chat history, LLM cache, token metering
guardrails.py           input guardrail, relevance gate, output guardrail
ingest.py               HTML → chunks → embeddings → Chroma
evaluate.py             scored evaluation and pipeline checks
generate_reports.py     overview, evaluation, token and guardrail reports
generate_design_docs.py HLD and LLD
report_kit.py           shared HTML / SVG helpers
Data/                   Beng_old.html (v1), Beng_new.html (v2)
reports/                generated HTML reports
architecture.html       architecture diagram
sample_prompts.md       prompts that trigger each guardrail and token feature
Proj_requirement.md     requirements, decisions and design notes
```

Generated and local-only (git-ignored): `.env`, `chroma_db/`, `llm_cache.db`, `.eval_llm_cache.db`, `evaluation_report.json`.

## Common tasks

| Task | How |
|---|---|
| Go back to v1 | click **Update embeddings (index v1 only)**, or `.venv/bin/python ingest.py v1` |
| Reset the vector DB and all caches | click **Clear all caches and DB** (reloading the page re-indexes v1), or delete `chroma_db/` |
| Clear the answer cache only | delete `llm_cache.db` |
| Add more knowledge | add a `<section>` with an `<h2>` and a `<p>` (under about 500 characters) to `Data/Beng_old.html` and/or `Data/Beng_new.html`, re-index, then re-run `evaluate.py` (a bigger KB raises the relevance floor: re-measure `MIN_RELEVANCE`, see the comment in `guardrails.py`) |
| Turn chat history off | `HISTORY_MESSAGES=0` in `.env` |
| Use another model | set `GROQ_MODEL` (and empty `GROQ_REASONING_EFFORT` if unsupported), then `evaluate.py --no-cache` |
| Add a guardrail pattern | append to `_INJECTION_PATTERNS` in `guardrails.py`, add a scenario and a benign control in `evaluate.py` (see LLD section 15) |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ModuleNotFoundError: No module named 'gradio'` | The system Python ran instead of the venv. Use `.venv/bin/python app.py`. |
| `GROQ_API_KEY is not set` | Add it to `.env` and restart. |
| "The Groq free-tier token limit has been reached" (HTTP 429) | The 200,000-token daily quota is used up. Wait for it to reset or use a paid tier. Questions answered before still work from the cache. |
| Long start-up on the first run | The embedding model is being downloaded once. |
| `torch` / Hugging Face warnings in the console | Harmless. |
| Browser says "Connection errored out" | The app process has stopped (for example it was restarted or crashed). Start it again with `./run.sh` (auto-restarts on a crash) and hard-refresh the tab. Make sure only one copy of the app is running: copies sharing `chroma_db/` can crash each other. |
| The knowledge-base card says `EMPTY` | The DB was cleared. Click an **Update embeddings** button or reload the page (re-indexes v1). |
| An answer says "I don't have that information" for a calculation | By design: only figures stated in the knowledge base may be shown, so derived numbers are replaced. The guardrail line under the answer shows the reason. |

## Known limits

- The guardrails are rule-based heuristics. A wrong claim built only from words, names and numbers that are in the retrieved text (for example mixing up v1 and v2) is not detected.
- Chat history is in memory: it is lost on restart.
- Re-indexing and clearing are not locked against concurrent questions.
- Two app processes must not share `chroma_db/`. On the development machine (macOS 27, Homebrew Python 3.13) the interpreter also crashed occasionally at start-up (segfaults inside CPython itself, reproduced twice, no app code involved); `run.sh` restarts the app automatically.
- Retrieval is plain vector search over small sections: heavily misspelt questions and very generic ones ("Tell me about the city") can retrieve the wrong sections, and the bot then says it has no information.
- The knowledge base is illustrative sample text written from general knowledge, not authoritative statistics. Verify the political facts (office holders, election results) before relying on them, since they change; the v2 document is dated October 2026.
- `requirements.txt` is unpinned. Tested with langchain-core 1.8.5, gradio 6.33.0, chromadb 1.5.9, sentence-transformers 6.3.0.

The full list, with suggested fixes, is in the LLD ("Known issues and technical debt").

## Version history

| Stage | What changed | File |
|---|---|---|
| 1. Original | Single "Update embeddings (index v2)" button; 5-section data files | `app_original.py` |
| 2. Classic | Added "index v1 only" and "Clear all caches and DB" buttons; knowledge base expanded to about 42 sections with politics and Siddaramaiah; relevance cut-off and pruning margin re-tuned for the larger KB | `app_classic.py` |
| 3. Final | Professional UI: theme, header, knowledge-base card, confirm step for clearing, guardrail / token / chunk panels, per-answer evidence block, example prompts, one progress indicator per action, `run.sh` launcher | `app.py` |
