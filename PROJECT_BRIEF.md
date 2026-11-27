# Project brief: Multi-agent RAG vs strong single-pass RAG

M2 Data Science project (ISI Mahdia, catalogue Project 7: "Plateforme RAG pour le
traitement et l'interrogation de collections documentaires").
Team: Bedis Bensaid, Amine Guitouni, Youssef Khabir.

## Research question

When retrieval is already strong (hybrid search plus reranking), does a multi-agent
layer still improve answer correctness and faithfulness, on which question types,
and at what cost in latency and LLM calls?

Everything in this repository serves that comparison. The grading grid rewards a
justified architecture, baselines, metrics, critical analysis and reproducibility,
so honest numbers matter more than features. A result such as "the agents help only
on comparison questions and triple the cost" is a valid outcome.

## Rules for you (Claude Code)

- Work phase by phase, in the order below. At the end of each phase, run the tests,
  show me what works, and stop for my approval before starting the next one.
- Never invent results. Every number in a table or in the README must come from a
  run whose raw outputs are saved in `results/`.
- Never invent bibliographic references. Leave the literature review to us.
- Develop on a small subset first (10 questions). Only run the full evaluation when
  I ask, and print the estimated number of LLM calls before it starts.
- Read the API key from `.env` (`ANTHROPIC_API_KEY`). Never print or commit it.
  Add `.env`, `data/`, `index/` and `cache/` to `.gitignore`.
- All settings live in `config.yaml` (model ID, chunk size, k, seeds). No magic
  numbers in the code.

## Code style: we must explain every line to our professor

The professor will open the code and question us on it. Readability comes before
cleverness, brevity and performance.

- Simple, linear Python. Plain functions first. Use a class only when it clearly
  makes the code easier to follow. No inheritance, no decorators of our own, no
  metaclasses, no abstract base classes, no design patterns for their own sake.
- One file, one job. Keep files under about 150 lines and functions under about
  30 lines. If a function does two things, split it.
- Names say what the thing does: `chunk_documents`, `search_bm25`, `search_dense`,
  `fuse_rankings`, `rerank_passages`, `grade_evidence`, `write_answer`. No
  abbreviations, no one-letter names except loop indexes.
- Each agent lives in its own file with one main function, and its prompt is a
  named constant at the top of that file so it is easy to find and read.
- Type hints on every function signature.
- Comments: few and short. One docstring line per function saying what it does.
  Add an inline comment only where the reason is not obvious from the code. No
  comment blocks, no banners, no commented-out code, no restating the code.
- No nested comprehensions, no chained one-liners, no lambda where a small named
  function is clearer.
- Keep the dependency list to what is in the Stack section. Do not add a library
  to save ten lines.
- Each pipeline has one entry function that reads like the diagram: the steps are
  called in order, top to bottom, with no hidden side effects.
- Write code and comments in English.

Also maintain `CODE_MAP.md` at the root, updated at the end of every phase:
- a table with one row per file: path, what it does, its main functions;
- a table with one row per important function: name, file, inputs, output, one
  line on what it does;
- for each pipeline (B0, B1, B2, multi-agent), the ordered list of functions
  called for one question, so we can follow a question from start to finish.

At the end of each phase, also give me a five-line plain-language explanation of
what was built, as if explaining it to the professor.

## Stack

- Python 3.11 or 3.12, one virtual environment, pinned `requirements.txt`
- Embeddings: Sentence Transformers, run locally on CPU (default `all-MiniLM-L6-v2`,
  model name in config)
- Vector store: ChromaDB, persisted in `index/`
- Lexical search: `rank_bm25`
- Fusion: Reciprocal Rank Fusion of the BM25 and dense rankings
- Reranker: a small cross-encoder from Sentence Transformers, run locally on CPU
  (default `cross-encoder/ms-marco-MiniLM-L6-v2`, name in config)
- Orchestration: LangGraph
- LLM: Claude through the `anthropic` SDK, called directly inside the LangGraph
  nodes (no `langchain-anthropic`). Model ID in `config.yaml`, default
  `claude-haiku-5-5`. For this model, do not send `temperature`, `top_p` or
  `top_k`. Adaptive thinking is on by default: set the `effort` parameter per agent
  in config (low for router, grader and judge; medium for the answer agent).
- Interface: Streamlit
- Tests: pytest

## Environment and known pitfalls

- I am on a metered 4G connection. Tell me the size before any download over
  50 MB, and never reinstall packages that are already present.
- Install CPU-only PyTorch first, from the PyTorch CPU package index, then the
  other packages. After a successful install, write the exact versions to
  `requirements.txt`.
- ChromaDB: always pass embeddings computed by our own Sentence Transformers
  model. Never rely on Chroma's default embedding function, which downloads a
  second model. At start-up, check that the Python `sqlite3` version is at least
  3.35 and stop with a clear message if not.
- Claude API rate limits: wrap every call in one client function with a
  requests-per-minute throttle (value in config), exponential backoff on HTTP 429,
  and the on-disk cache, so an interrupted evaluation resumes where it stopped.
  Before the full run, print the estimated number of calls and the expected
  duration.
- Reproducibility comes from the cache and repeated runs, not from a fixed
  temperature (the model does not accept sampling parameters).
- Streamlit: load the embedding model, reranker and indexes once with
  `st.cache_resource`. Set the file watcher to `none` in `.streamlit/config.toml`
  to avoid the known Streamlit and PyTorch watcher error.

## Data

Two corpora go through the same ingestion code and are stored as two separate
collections.

**MultiHop-RAG** (Tang and Yang, 2024), the benchmark. A corpus of English news
articles with 2,556 queries, ground-truth answers and the supporting evidence for
each query. Query types: inference, comparison, temporal and null (unanswerable).
Source: the Hugging Face dataset `yixuantt/MultiHopRAG`. Download only the two
files `corpus.json` and `MultiHopRAG.json` (about 12 MB together) into
`data/raw/multihop/`; do not clone the GitHub repository. Record the licence shown
on the dataset page in the README.
The benchmark set is a fixed, stratified sample of 200 queries (50 per type, seed
in config), saved to `eval/questions_multihop.jsonl`.

**BBC News**, the corpus required by the course catalogue (Kaggle "BBC News
Classification", about 2,200 short news articles in 5 categories). I download it
manually into `data/raw/bbc/`. It is the default collection in the assistant, and
it has its own test set: generate 40 candidate questions (single-document,
multi-document and unanswerable, each with a reference answer and supporting
`doc_id`) into `eval/questions_bbc_draft.jsonl`. We review and correct them by
hand and save the validated file as `eval/questions_bbc.jsonl`. Never evaluate on
the draft.

## Phases

### Phase 1: Ingestion and index
- Load the articles of both corpora and clean them (encoding, whitespace, duplicate
  articles, empty or very short texts). Report what was removed.
- Keep a stable `doc_id` plus the available metadata (title, source, date, category).
- Chunk with overlap (size and overlap in config), keep `doc_id` and chunk position.
- Build both indexes over the same chunks: ChromaDB (dense) and BM25 (lexical).
  Make the build idempotent.
- Notebook `notebooks/01_data_preparation.ipynb` documenting each corpus
  (size, length distribution, sources or categories) and the chunking choice.

### Phase 2: Single-pass baselines
- B0: LLM alone, no retrieval.
- B1: dense retrieval + one generation call (naive RAG).
- B2: hybrid retrieval (BM25 + dense, RRF) + reranking + one generation call.
  This is the strong baseline that the multi-agent system must beat.

All baselines answer with citations as `[doc_id]` and may answer
"insufficient information".

### Phase 3: Multi-agent pipeline (LangGraph)
It uses the same hybrid + rerank retriever as B2, so any gain comes from the agents.
1. Router agent: classifies the question as simple or complex. Simple questions go
   through the B2 path directly; complex ones continue below.
2. Query agent: splits the question into sub-questions.
3. Retrieval agent: runs one hybrid + rerank search per sub-question, merges and
   deduplicates.
4. Grader agent: judges whether the passages are sufficient. If not, sends a
   reformulated query back to retrieval. Maximum 1 loop (in config).
5. Answer agent: writes the answer using only the retained passages, cites
   `[doc_id]` for each claim, and answers "insufficient information" when the
   evidence is missing.

Log every agent step (input, output, tokens, duration) to a JSONL trace per question.

### Phase 4: Evaluation
- Systems: B0, B1, B2, multi-agent, and three ablations of the multi-agent system
  (without router, without query agent, without grader).
- Metrics, per system and per query type:
  - Retrieval: hit@k and MRR against the ground-truth evidence
  - Answer accuracy against the ground-truth answer (normalised match; use an LLM
    judge only for answers that cannot be matched, and save its verdicts)
  - Faithfulness: share of the claims in the answer that are supported by the
    cited passages (LLM judge with a fixed prompt; save its verdicts)
  - Correct abstention rate on null queries
  - Citation accuracy: share of cited `doc_id` that appear in the evidence list
  - Cost: LLM calls, input and output tokens, latency
- Run the same systems and metrics on the validated BBC News test set and report
  it in a separate table.
- Today: one run of B0, B1, B2 and the multi-agent system on 100 of the 200
  benchmark queries. Later: the remaining queries, the three ablations, and three
  runs with mean and standard deviation.
- Output: `results/` with raw per-question outputs, one summary CSV, and the plots
  (accuracy per system and query type, accuracy versus cost).

### Phase 5: Prototype and documentation
- Streamlit app: choose the collection (BBC News by default, or MultiHop-RAG), ask
  a question, choose the system (B2 or multi-agent), see the answer, the cited
  sources with the passages, and the agent trace.
- README: installation, how to rebuild the index, how to rerun the evaluation, the
  results table generated from `results/`, one or two sentences justifying each
  design choice, and a "limits" section.
- One script with simple commands for: index, eval-smoke, eval-full, app.
- Final pass on `CODE_MAP.md` so it matches the code exactly.

## Repository layout

```
PROJECT_BRIEF.md
CODE_MAP.md
README.md
config.yaml
requirements.txt
src/
  config.py            load config.yaml
  llm_client.py        one function to call Claude (throttle, retry, cache)
  ingestion/           load, clean, chunk
  retrieval/           dense search, BM25 search, fusion, reranking
  baselines/           B0, B1, B2
  agents/              router, query, retrieval, grader, answer, graph
  eval/                metrics, judge, run evaluation, plots
app/streamlit_app.py
eval/questions_multihop.jsonl
eval/questions_bbc.jsonl
notebooks/01_data_preparation.ipynb
results/
tests/
```

## Out of scope

Fine-tuning, graph-based RAG, contextual chunk enrichment, authentication,
deployment, more than five agents.
