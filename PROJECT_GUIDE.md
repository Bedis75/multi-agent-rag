# Project guide: understand and explain the whole project

This guide explains the project from zero: the vocabulary, the core ideas, the architecture, the
important functions, the data formats, the design choices, the results, and the questions the
professor is likely to ask. For the exact list of files and functions, see [CODE_MAP.md](CODE_MAP.md);
for installation and commands, see [README.md](README.md).

**Contents**

1. [The project in one minute](#1-the-project-in-one-minute)
2. [Glossary of abbreviations and terms](#2-glossary-of-abbreviations-and-terms)
3. [Core ideas explained](#3-core-ideas-explained)
4. [Architecture](#4-architecture)
5. [Following one question through each system](#5-following-one-question-through-each-system)
6. [The evaluation](#6-the-evaluation)
7. [Data formats (what is saved, and where)](#7-data-formats-what-is-saved-and-where)
8. [Important functions](#8-important-functions)
9. [Settings (`config.yaml`)](#9-settings-configyaml)
10. [Design choices and why](#10-design-choices-and-why)
11. [Results of the first run](#11-results-of-the-first-run)
12. [Questions the professor may ask, with answers](#12-questions-the-professor-may-ask-with-answers)

---

## 1. The project in one minute

**Problem.** A large language model (LLM) answers questions from what it learned during training. It
does not know our documents, and it may invent facts. **RAG** (retrieval-augmented generation) fixes
this: first *search* the documents for passages related to the question, then give those passages to
the LLM and ask it to answer *only from them*, citing its sources.

**Research question.** When the search is already strong (keyword search + meaning search + reranking),
does adding several cooperating LLM "agents" still improve the answers? On which kinds of questions?
And how much more does it cost in time and in LLM calls?

**What we built.**

| System | One-line description |
|---|---|
| **B0** | The LLM alone, no documents (measures what the model already knows) |
| **B1** | Naive RAG: meaning search (top 8 passages) + one answer call |
| **B2** | Strong RAG: keyword search + meaning search, merged (RRF), reordered by a reranker (top 8) + one answer call |
| **Multi-agent** | A LangGraph pipeline of 5 agents: router, query, retrieval, grader, answer |
| **3 ablations** | The multi-agent system with one agent removed (router, query or grader) |

Everything is measured on **MultiHop-RAG**, a public benchmark with known answers, and the prototype also
works on **BBC News**, the corpus required by the course catalogue.

**Main finding so far (run `first-100`, 100 questions).** The multi-agent system is right on 80% of the
questions against 66% for B2, mainly on *comparison* questions, at about 4.5 LLM calls and 4 times the
latency per question. Details in [section 11](#11-results-of-the-first-run).

---

## 2. Glossary of abbreviations and terms

### Abbreviations

| Abbreviation | Stands for | Meaning in this project |
|---|---|---|
| **RAG** | Retrieval-Augmented Generation | Search the documents first, then let the LLM answer from the passages found |
| **LLM** | Large Language Model | The text-generating model; here Claude Haiku 5.5 (`claude-haiku-5-5`) |
| **API** | Application Programming Interface | How our code talks to Claude over the internet |
| **SDK** | Software Development Kit | The `anthropic` Python package that wraps the API |
| **BM25** | Best Matching 25 | Classic keyword-search score (the 25th variant of the "best match" family) |
| **TF / IDF** | Term Frequency / Inverse Document Frequency | How often a word appears in a passage / how rare it is in the whole collection; BM25 is built on both |
| **RRF** | Reciprocal Rank Fusion | A way to merge two rankings using only the positions, not the scores |
| **HNSW** | Hierarchical Navigable Small World | The graph index ChromaDB uses to find the nearest vectors quickly |
| **ANN** | Approximate Nearest Neighbours | Finding the closest vectors fast, accepting a tiny chance of missing one |
| **MRR** | Mean Reciprocal Rank | Average of 1 / (position of the first correct document) |
| **hit@k** | Hit at k | 1 if at least one evidence document is in the top k, else 0 |
| **recall@k** | Recall at k | Share of the evidence documents found in the top k |
| **CPU** | Central Processing Unit | The processor; our embedding model and reranker run on it (no graphics card) |
| **JSON / JSONL** | JavaScript Object Notation / JSON Lines | Text formats for data; JSONL = one JSON object per line |
| **CSV** | Comma-Separated Values | Table format, used for `results/summary.csv` |
| **RPM** | Requests Per Minute | Our limit on calls to Claude (50) |
| **HTTP 429** | "Too Many Requests" status code | The API's answer when we call too fast; we wait and retry |
| **NFKC** | Unicode Normalization Form KC | Turns look-alike characters into one standard form (e.g. non-breaking space → space) |
| **SHA-256** | Secure Hash Algorithm, 256 bits | Turns any text into a fixed fingerprint; used for the cache keys and the index fingerprints |
| **MiniLM** | Mini Language Model (small BERT) | The small model behind both our embedding model and our reranker |
| **BERT** | Bidirectional Encoder Representations from Transformers | The family of text encoders MiniLM comes from |
| **MS MARCO** | Microsoft MAchine Reading COmprehension | A large search dataset; our reranker was trained on it |
| **UI** | User Interface | The Streamlit web page |
| **CSS** | Cascading Style Sheets | The styling code of the web page (colours, spacing) |
| **venv** | Virtual environment | A private Python installation for the project (`.venv/`) |
| **ODC-BY** | Open Data Commons Attribution License | MultiHop-RAG's licence: free to use if you credit the source |
| **B0 / B1 / B2** | Baseline 0 / 1 / 2 | Our three reference systems (no retrieval / naive RAG / strong RAG) |

### Terms

| Term | Meaning |
|---|---|
| **Corpus / collection** | The set of documents searched (MultiHop-RAG: 609 news articles; BBC: 2,124 after cleaning) |
| **Document (`doc_id`)** | One article. IDs: `mh-012` (MultiHop, position in the file), `bbc-1833` (BBC, Kaggle ArticleId) |
| **Chunk / passage (`chunk_id`)** | A piece of 150 words of an article: `mh-012#3` = 4th chunk of `mh-012` |
| **Chunking** | Cutting articles into chunks so each one fits the embedding model and stays on one topic |
| **Overlap** | Consecutive chunks share 30 words, so a sentence cut at a boundary is whole in one of them |
| **Token / word piece** | The unit models read: a word or part of a word (`unhappiness` → `un`, `##happi`, `##ness`) |
| **Embedding / vector** | A list of 384 numbers representing the meaning of a text; similar meanings → close vectors |
| **Cosine similarity** | How close two vectors point in the same direction (1 = same meaning, 0 = unrelated) |
| **Dense retrieval** | Search by embeddings (meaning), as opposed to **lexical / sparse retrieval** (exact words, BM25) |
| **Hybrid retrieval** | Using both dense and lexical search, then merging |
| **Bi-encoder** | Encodes question and passage *separately* into vectors (fast; used for dense search) |
| **Cross-encoder / reranker** | Reads question and passage *together* and outputs one relevance score (slower, more precise) |
| **Top-k** | The k best results of a ranking |
| **Prompt / system prompt** | The instructions given to the LLM; the system prompt sets its role and rules |
| **Agent** | Here: one step with one job and one prompt (router, query, retrieval, grader, answer) |
| **LangGraph** | A Python library to build a pipeline as a graph: nodes (steps), edges (order), shared state |
| **State** | The dictionary all agents read and write (question, passages, answer, trace…) |
| **Conditional edge** | A branch in the graph chosen at run time (e.g. router → simple or complex path) |
| **Trace** | The log of every step of one question: input, output, tokens, duration |
| **Abstention** | Answering "Insufficient information" instead of guessing |
| **Null question** | A benchmark question whose answer is not in the corpus; the correct output is an abstention |
| **Faithfulness** | Share of the claims of an answer that its cited passages actually support |
| **Citation accuracy** | Share of the cited documents that are real evidence for the question |
| **LLM judge** | An LLM asked, with a fixed prompt, to grade an answer |
| **Ablation** | Removing one component to measure what it contributes |
| **Sign test** | A simple statistical test on paired wins and losses (section 3.9) |
| **p-value** | Probability of seeing a difference at least this large if the two systems were equally good |
| **Effort** | Claude setting (low / medium / high) controlling how much the model reasons before answering |
| **Cache** | Saved copies of every Claude reply on disk, so a repeated request costs nothing and gives the same answer |
| **Idempotent** | Running it twice gives the same result and does no extra work (our index build) |
| **Seed** | A fixed number that makes "random" choices repeatable (sample of questions) |
| **Stratified sample** | A sample with the same number of questions of each type (50 per type) |

---

## 3. Core ideas explained

### 3.1 RAG (retrieval-augmented generation)

```
question ──► SEARCH the documents ──► top passages ──► LLM: "answer only from these, cite [doc_id]" ──► answer
```

Why: the LLM does not know our articles, can be out of date, and can invent facts. Giving it the
passages makes the answer **grounded** (based on sources) and **checkable** (each claim cites a document).
RAG has two halves, and both can fail: the **retriever** can miss the right passage, and the
**generator** (the LLM) can misuse it. Our metrics measure each half separately.

### 3.2 Chunking

Articles are cut into windows of **150 words with 30 words of overlap** (`split_into_windows`):

```
words:   0 ................ 149
                    120 ................ 269
                                    240 ................ 389
         └─ chunk #0 ─┘ └─ overlap ─┘ ...
```

- Small enough: the embedding model reads at most 256 word pieces; 150 words ≈ 200 word pieces, and the
  notebook measured that 99% of chunks fit.
- Big enough: a chunk keeps a few sentences of context.
- Overlap: a fact cut at a boundary still appears whole in the next chunk.

Result: 9,010 chunks for MultiHop-RAG, 7,431 for BBC.

### 3.3 Dense retrieval (search by meaning)

The model `all-MiniLM-L6-v2` turns each chunk into a vector of 384 numbers. Texts with similar meaning
get vectors pointing in similar directions. The question is turned into a vector the same way, and we
look for the chunks with the highest **cosine similarity**:

```
cosine(a, b) = (a · b) / (|a| × |b|)      (we normalise vectors to length 1, so it is just a · b)
```

The vectors are stored in **ChromaDB**, which uses an **HNSW** graph to find the nearest ones quickly.
Strength: finds paraphrases ("car" ~ "automobile"). Weakness: can miss exact names, numbers and rare words.

### 3.4 BM25 (search by keywords)

BM25 scores a chunk for a query by adding, for each query word that appears in the chunk:

- more points if the word appears **often in this chunk** (term frequency, with diminishing returns),
- more points if the word is **rare in the whole collection** (inverse document frequency: "Fortune" counts
  more than "the"),
- a correction for chunk length (a long chunk naturally contains more words).

We use the `rank_bm25` library (`BM25Okapi`, default parameters). Strength: exact names, sources, numbers.
Weakness: no synonyms.

### 3.5 Hybrid search and RRF (reciprocal rank fusion)

BM25 scores (e.g. 0 to 30) and cosine scores (−1 to 1) are on different scales, so we cannot add them.
RRF uses only the **position** of each passage in each list:

```
RRF score(passage) = Σ over the rankings  1 / (k + rank)        with k = 60
```

Example with two rankings:

| Passage | Dense rank | BM25 rank | RRF score |
|---|---|---|---|
| A | 1 | 3 | 1/61 + 1/63 = 0.0323 |
| C | 3 | 1 | 1/63 + 1/61 = 0.0323 |
| B | 2 | – | 1/62 = 0.0161 |
| D | – | 2 | 1/62 = 0.0161 |

A passage found by **both** searches beats one found by only one. The constant 60 softens the
difference between rank 1 and rank 2. (This example is the test `test_fuse_rankings_rewards_passages_found_by_both_retrievers`.)

### 3.6 Reranking with a cross-encoder

```
Bi-encoder (dense search):   question ─► vector     passage ─► vector     compare vectors     (fast, approximate)
Cross-encoder (reranker):    [question + passage] ─► one model ─► relevance score            (slow, precise)
```

A cross-encoder reads the question and the passage **together**, so it sees how they relate word by word.
It is too slow to run on 9,010 chunks, so we run it only on the ~30–60 candidates from RRF and keep the
best **8**. Our reranker, `ms-marco-MiniLM-L6-v2`, was trained on the MS MARCO search dataset. Its
score is a raw relevance value (can be negative); only the order matters.

**B2 = BM25 top 30 + dense top 30 → RRF → cross-encoder → top 8 → one answer call.**

### 3.7 Agents and LangGraph

An **agent** here is a step with one job, its own prompt, and the right to make one decision. LangGraph
connects them as a **graph**: nodes are agents, edges say what runs next, and **conditional edges** choose
a branch from the state. All agents share one **state** (`AgentState` in `src/agents/state.py`).

```
                    ┌──────── simple ───────► B2 path (search + 1 answer call) ──────────────► END
question ─► ROUTER ─┤
                    └─ complex ─► QUERY AGENT ─► RETRIEVAL AGENT ─► GRADER ─┬─ enough ─► ANSWER AGENT ─► END
                                  (sub-questions)  (B2 search each)    ▲     │
                                                                       └─────┘ not enough + new query
                                                                         (at most 1 extra search)
```

| Agent | Job | LLM call? | Effort |
|---|---|---|---|
| Router | Is the question simple (one fact, one article) or complex (several articles)? | yes | low |
| Query agent | Split a complex question into up to 4 self-contained sub-questions | yes | low |
| Retrieval agent | Run B2's search for each sub-question; merge without duplicates | **no** | – |
| Grader | Keep the useful passages; enough to answer? If not, write one new search query | yes | low |
| Answer agent | Answer from the kept passages only, cite `[doc_id]`, or say "Insufficient information" | yes | medium |

Calls per question: simple path = 2; complex path = 4 (router, query, grader, answer), or 5 if the grader
asks for the extra search.

### 3.8 The LLM judge

Most answers are short (a name, Yes/No), so we first compare them to the reference by **normalised
matching** (lowercase, no punctuation, no "the/a/an"). Only when matching cannot decide (e.g. reference
"Consistent", answer "Yes") do we ask Claude, with a **fixed prompt**, whether the two mean the same.
The judge also measures **faithfulness**: it splits the explanation into claims and checks each claim
against the cited passages. Every verdict is saved in `results/runs/<run>/judgments/`.

### 3.9 The sign test (are the wins real or luck?)

Compare two systems **question by question**. Ignore questions both got right or both got wrong; keep
only the **discordant** ones. If the systems were equally good, each discordant question would be a coin
flip. The sign test computes the probability of a split at least as lopsided as ours:

```
first-100, all types: agents alone right on 15 questions, B2 alone right on 1 question.
P(1 or fewer heads out of 16 fair coin flips, two-sided) = 2 × (1 + 16) / 2^16 ≈ 0.0005
```

So the overall gain is very unlikely to be luck. On *temporal* questions (4 vs 1), p = 0.375: not
conclusive. Code: `sign_test_p_value` in `src/eval/paired_comparison.py`.

---

## 4. Architecture

### 4.1 Layers

```
 ┌─────────────────────────────────────────────────────────────────────────────────────┐
 │ 7. PROTOTYPE      app/streamlit_app.py · results_view.py · theme.py · examples.py    │
 ├─────────────────────────────────────────────────────────────────────────────────────┤
 │ 6. EVALUATION     src/eval/  run_systems → score_run → summarize → plots            │
 │                   answer_matching · retrieval_metrics · judge · paired_comparison    │
 ├─────────────────────────────────────────────────────────────────────────────────────┤
 │ 5. SYSTEMS        src/baselines/  B0 · B1 · B2        src/agents/  graph + 5 agents   │
 ├─────────────────────────────────────────────────────────────────────────────────────┤
 │ 4. LLM ACCESS     src/llm_client.py  (throttle · retry · cache)  +  answer_format.py │
 ├─────────────────────────────────────────────────────────────────────────────────────┤
 │ 3. RETRIEVAL      src/retrieval/  embedder · dense_index · bm25_index · fusion ·     │
 │                   reranker · retriever                                               │
 ├─────────────────────────────────────────────────────────────────────────────────────┤
 │ 2. INGESTION      src/ingestion/  load_multihop · load_bbc · clean · chunk ·         │
 │                   prepare_corpus           (entry: src/build_index.py)               │
 ├─────────────────────────────────────────────────────────────────────────────────────┤
 │ 1. DATA           data/raw/ (corpora) · index/ (Chroma + BM25) · cache/ (Claude)     │
 │                   eval/ (question sets) · results/ (outputs, scores, summary, plots) │
 └─────────────────────────────────────────────────────────────────────────────────────┘
  Settings for every layer: config.yaml (read by src/config.py)
  Commands for every layer: run.py  (index · eval-smoke · eval-full · app · results)
```

Each layer only calls the layers below it. Rules from the brief: one file = one job, files under ~150
lines, functions under ~30 lines, type hints, one-line docstrings, no magic numbers (all in `config.yaml`).

### 4.2 Folders

| Folder | Contents | In git? |
|---|---|---|
| `src/` | All the Python code of the pipelines | yes |
| `app/` | The Streamlit prototype | yes |
| `tests/` | 48 pytest tests (no API calls: Claude is replaced by a fake) | yes |
| `eval/` | Question sets: `questions_multihop.jsonl` (200), BBC draft and validated sets | yes |
| `results/` | Raw outputs, traces, scores, judge verdicts, `summary.csv`, plots | yes |
| `notebooks/` | `01_data_preparation.ipynb` (corpus statistics, chunking choice) | yes |
| `data/` | Raw and processed corpora | no (`.gitignore`) |
| `index/` | ChromaDB database and BM25 files | no |
| `cache/` | One JSON file per Claude reply | no |
| `.env` | The API key (`ANTHROPIC_API_KEY`) | **never** |

### 4.3 Two things that make results trustworthy

1. **The on-disk cache** (`src/llm_client.py`). Each request (model, prompt, question, effort) is hashed with
   SHA-256; the reply is saved in `cache/llm/<hash>.json`. Same request → same file → same answer, no cost.
   An interrupted run resumes where it stopped. The cached file keeps the original duration and token
   counts, so cost metrics stay the same on a rerun.
2. **Every number comes from saved files.** The README tables are generated from `results/summary.csv` by
   `src/eval/results_table.py`; nothing is typed by hand.

---

## 5. Following one question through each system

### 5.1 Ingestion and index (done once: `python run.py index`)

```
corpus.json / BBC CSV
  → load_multihop_articles / load_bbc_articles      one dict per article, stable doc_id
  → clean_articles                                  NFKC, control characters, whitespace;
                                                    removes empty, < 50 words, duplicates (BBC: 101)
  → chunk_documents                                 150 words, 30 overlap, chunk_id = doc_id#position
  → build_dense_if_needed  → embed_texts → write_dense_index   (ChromaDB, our own vectors, cosine)
  → build_bm25_if_needed   → build_bm25_index → save_bm25_index (pickle file)
```

Both builds first compare a **fingerprint** (SHA-256 of all chunk ids and texts, plus the model name)
with the saved one; if equal, they skip. That makes the build **idempotent**.

### 5.2 B0 (no retrieval)

`answer_b0` → `call_claude(LLM_ONLY_PROMPT)` → `parse_answer` → `build_record`. One call.

### 5.3 B1 (naive RAG)

`answer_b1` → `retrieve_dense` (top 8 by cosine) → `write_rag_answer` (one call, `RAG_ANSWER_PROMPT`) → `build_record`.

### 5.4 B2 (strong RAG)

```
answer_b2
  → retrieve_hybrid_reranked
        embed_query → search_dense (top 30)
        search_bm25 (top 30)
        fuse_rankings (RRF, k = 60)
        rerank_passages (cross-encoder → top 8)
  → write_rag_answer (same prompt and function as B1)
  → build_record
```

B1 and B2 share the **same answer prompt and the same function**: the only difference is the retriever.

### 5.5 Multi-agent

```
answer_multi_agent → run_agent_graph → build_agent_graph → graph.invoke(initial_state(question))
  classify_question (router)
    simple  → answer_with_b2_path  = exactly B2 → END
    complex → split_question (query agent)          sub_questions = ["...", "..."]
            → retrieve_for_queries (retrieval)       B2 retriever per sub-question, interleaved, no duplicates
            → grade_evidence (grader)                keeps relevant passages; next_step = "answer" or "retrieve"
                 └─ "retrieve" (max 1 time): new query → retrieve_for_queries → grade_evidence again
            → write_answer (answer agent)            same rules as B2's prompt (a test checks it)
  → build_record + route, sub_questions, grader_loops, candidate_doc_ids
```

**Interleaving** (`interleave_rankings`): take rank 1 of every sub-question, then rank 2 of every
sub-question, and so on, so each sub-question is represented near the top.

**Fairness rules** (so a gain comes from the agents, not from something else):

- the retrieval agent calls **exactly** B2's retriever;
- the answer agent's prompt is **identical** to B2's (`test_answer_agent_uses_the_same_rules_as_b2`);
- same LLM, same effort for the answer step (medium), same index.

### 5.6 The Claude client (`call_claude`, used by every LLM step)

```
call_claude(system_prompt, user_message, effort, config)
  → build_request          model, max_tokens, system, messages, output_config.effort
                           (no temperature / top_p / top_k: this model rejects them)
  → make_cache_key         SHA-256 of the request
  → cache hit?  yes → return the saved reply (from_cache = True)
                no  → send_with_retries
                        wait_for_throttle     at most 50 requests per minute
                        messages.create
                        on 429 / 5xx / network error: wait 2, 4, 8, ... s (or the server's retry-after), max 6 tries
                      → save the reply in cache/llm/<hash>.json
```

---

## 6. The evaluation

### 6.1 Question sets

- **MultiHop-RAG**: 2,556 questions with answers and evidence articles. We drew a fixed **stratified**
  sample of **200** (50 per type, seed 42) → `eval/questions_multihop.jsonl`. The four types:

| Type | What it asks | Example answer |
|---|---|---|
| inference | Who/what, combining facts from several articles | "Sam Bankman-Fried" |
| comparison | Do two sources agree / differ? | "Yes" / "No" |
| temporal | Did something change between two dates? | "Yes" / "Consistent" |
| null | The answer is not in the corpus | "Insufficient information" |

- Each question has `rank_in_type` (0–49): `rank_in_type < 25` gives the 100-question subset (25 per type).
- **BBC News**: 40 draft questions generated by Claude (15 single-document, 15 multi-document, 10
  unanswerable) in `eval/questions_bbc_draft.jsonl`; only the human-validated `eval/questions_bbc.jsonl` is
  ever evaluated.

### 6.2 Metrics

| Metric | Computed from | How |
|---|---|---|
| **Accuracy** | short answer vs reference | normalised match; LLM judge only if undecidable |
| **hit@5** | ranked distinct `doc_id`s vs evidence | 1 if any evidence document in the top 5 |
| **recall@5** | same | share of evidence documents in the top 5 |
| **MRR** | same | mean of 1 / rank of the first evidence document |
| **Citation accuracy** | cited `doc_id`s vs evidence | share of citations that are evidence documents |
| **Faithfulness** | explanation vs cited passages | share of claims supported (LLM judge) |
| **Abstention on null** | null questions | share answered "Insufficient information" (higher is better) |
| **False abstention** | answerable questions | share wrongly answered "Insufficient information" (lower is better) |
| **Cost** | trace | LLM calls, input/output tokens, latency per question |

Worked example for one question with evidence `[mh-250, mh-251]` and ranking `[mh-250, mh-404, mh-251, …]`:
hit@5 = 1, recall@5 = 2/2 = 1, reciprocal rank = 1/1 = 1. If the answer cites `[mh-250, mh-404, mh-251]`,
citation accuracy = 2/3 (`mh-404` is not evidence, even if it is a real, relevant article).

Retrieval metrics use `candidate_doc_ids`: for B1/B2 the 8 passages' documents; for the agents, every
document they retrieved (before the grader filters), in interleaved order.

### 6.3 Evaluation pipeline

```
python -m src.eval.run_systems --systems b0 b1 b2 multi_agent --limit 100 --run-name first-100
   prints "up to N LLM calls, about M minutes" → runs → results/runs/first-100/multihop_<system>.jsonl + traces/
python -m src.eval.evaluate --run-name first-100
   score_run → scores/ + judgments/ → summarize → results/summary.csv → plots → results/plots/
python -m src.eval.paired_comparison --run-name first-100
   results/paired_first-100_multihop_b2_vs_multi_agent.csv (wins, losses, sign test)
python -m src.eval.results_table --run-name first-100
   rewrites the README tables from the CSV files
```

`python run.py eval-smoke` and `python run.py eval-full` chain these steps.

---

## 7. Data formats (what is saved, and where)

### 7.1 One output record (`results/runs/<run>/<collection>_<system>.jsonl`, one line per question)

Real example from `first-100`, multi-agent (shortened):

```json
{
  "system": "multi_agent",
  "question_id": "mhq-2345", "question_type": "comparison",
  "question": "Does the Engadget article suggest that consumers should delay holiday shopping ...?",
  "short_answer": "No",
  "explanation": "The Engadget articles do not suggest delaying holiday shopping ... [mh-250] ... [mh-251].",
  "cited_doc_ids": ["mh-250", "mh-404", "mh-251"],
  "retrieved_doc_ids": ["mh-250", "mh-251", "mh-404", "mh-222"],
  "candidate_doc_ids": ["mh-250", "mh-251", "mh-404", "mh-222", "mh-450", "mh-074", "mh-029"],
  "passages": [{"chunk_id": "mh-250#0", "doc_id": "mh-250", "title": "...", "source": "Engadget",
                "date": "2023-10-10T17:41:37+00:00", "score": -3.11, "text": "..."}],
  "llm_calls": 4, "input_tokens": 8938, "output_tokens": 910, "latency_seconds": 8.156,
  "route": "complex", "sub_questions": ["...", "..."], "grader_loops": 0,
  "gold_answer": "no", "evidence_doc_ids": ["mh-250", "mh-251"],
  "trace": ["... one entry per step, see below ..."]
}
```

`retrieved_doc_ids` = documents of the passages the answer step saw; `candidate_doc_ids` = everything
retrieved (used for retrieval metrics).

### 7.2 One trace step (`traces/<collection>_<system>/<question_id>.jsonl`, one line per step)

```json
{"step": "grader_agent", "input": {"passage_count": 15},
 "output": {"relevant_passages": [1, 2, 3, 4, 5, 6, 12], "sufficient": true, "new_query": "",
            "retained_chunk_ids": ["mh-250#0", "mh-251#2", "..."], "next_step": "answer"},
 "duration_seconds": 1.64, "llm_call": true, "input_tokens": 5704, "output_tokens": 249, "from_cache": true}
```

### 7.3 One score line (`scores/<collection>_<system>.jsonl`)

```json
{"question_id": "mhq-2345", "system": "multi_agent", "question_type": "comparison",
 "correct": true, "judged": false, "abstained": false,
 "hit_at_k": 1.0, "recall_at_k": 1.0, "reciprocal_rank": 1.0,
 "citation_accuracy": 0.667, "faithfulness": 1.0,
 "llm_calls": 4, "input_tokens": 8938, "output_tokens": 910, "latency_seconds": 8.156}
```

### 7.4 The answer format every system uses

```
ANSWER: <short answer: a name, number, date, Yes/No, or Insufficient information>
EXPLANATION: <1–4 sentences, each claim followed by its [doc_id]>
```

`parse_answer` splits it; `extract_cited_doc_ids` collects the `[mh-…]` / `[bbc-…]` ids.

---

## 8. Important functions

The ~30 functions to know. Full list in [CODE_MAP.md](CODE_MAP.md).

| Function | File | What to say about it |
|---|---|---|
| `clean_articles` | `src/ingestion/clean.py` | Normalises text and removes empty, short (< 50 words) and duplicate articles; returns a report of what was removed |
| `split_into_windows` | `src/ingestion/chunk.py` | Overlapping 150-word windows; refuses overlap ≥ size |
| `chunk_documents` | `src/ingestion/chunk.py` | Chunks every article and keeps `doc_id`, position and metadata |
| `prepare_corpus` | `src/ingestion/prepare_corpus.py` | Load → clean → chunk, saves each step in `data/processed/` |
| `fingerprint_chunks` | `src/retrieval/fingerprint.py` | SHA-256 of the chunks (+ model name): decides whether an index must be rebuilt |
| `embed_texts` / `embed_query` | `src/retrieval/embedder.py` | MiniLM on CPU, unit-length vectors |
| `write_dense_index` | `src/retrieval/dense_index.py` | Writes our vectors to ChromaDB, cosine space, no Chroma model |
| `search_dense` | `src/retrieval/dense_index.py` | Top-k by cosine similarity |
| `search_bm25` | `src/retrieval/bm25_index.py` | Top-k by BM25 score |
| `fuse_rankings` | `src/retrieval/fusion.py` | RRF: Σ 1/(60 + rank) |
| `rerank_passages` | `src/retrieval/reranker.py` | Cross-encoder scores, keeps the best 8 |
| `retrieve_hybrid_reranked` | `src/retrieval/retriever.py` | **The B2 retriever**, also used by the agents |
| `call_claude` | `src/llm_client.py` | **The only place that calls Claude**: cache, throttle, retry |
| `parse_answer` | `src/answer_format.py` | Reads `ANSWER:` / `EXPLANATION:` and the citations |
| `write_rag_answer` | `src/baselines/rag_answer.py` | The single answer call of B1 and B2 |
| `answer_b0` / `answer_b1` / `answer_b2` | `src/baselines/` | The three baselines, each one entry function |
| `classify_question` | `src/agents/router_agent.py` | Router: simple or complex |
| `split_question` | `src/agents/query_agent.py` | Up to 4 self-contained sub-questions |
| `retrieve_for_queries` | `src/agents/retrieval_agent.py` | B2 search per sub-question, interleaved, deduplicated |
| `grade_evidence` | `src/agents/grader_agent.py` | Keeps relevant passages, may trigger one more search |
| `write_answer` | `src/agents/answer_agent.py` | Final answer from the kept passages |
| `build_agent_graph` | `src/agents/graph.py` | Wires the LangGraph nodes; three flags give the ablations |
| `build_record` | `src/record.py` | The common output of every system, with cost from the trace |
| `run_evaluation` | `src/eval/run_systems.py` | Runs systems on questions, prints the estimate, resumes |
| `match_answer` | `src/eval/answer_matching.py` | True / False / None (None → judge) |
| `judge_faithfulness` | `src/eval/judge.py` | Claims supported by the cited passages |
| `score_record` | `src/eval/score_run.py` | All metrics of one question |
| `build_summary_rows` | `src/eval/summarize.py` | Means per run, system, question type → `summary.csv` |
| `sign_test_p_value` | `src/eval/paired_comparison.py` | Exact two-sided sign test |

A detail the professor may notice: agent node functions take a parameter called **`settings`** instead
of `config`, because LangGraph reserves the name `config` for its own run options. The graph binds our
settings with `functools.partial(..., settings=config)`.

---

## 9. Settings (`config.yaml`)

| Setting | Value | Why |
|---|---|---|
| `cleaning.min_words` | 50 | Shorter texts are not real articles |
| `chunking.chunk_size_words` / `chunk_overlap_words` | 150 / 30 | Fits the 256 word-piece limit; overlap keeps facts whole |
| `models.embedding_model` | `all-MiniLM-L6-v2` | Small, fast on CPU, 384 dimensions |
| `models.reranker_model` | `ms-marco-MiniLM-L6-v2` | Small cross-encoder trained for search |
| `retrieval.candidates_per_retriever` | 30 | Enough candidates for the reranker without slowing it |
| `retrieval.rrf_k` | 60 | The usual RRF constant |
| `retrieval.final_passages` | 8 | ~3k tokens of context per answer |
| `llm.model` | `claude-haiku-5-5` | Cheap enough to run every system on every question |
| `llm.requests_per_minute` | 50 | Stay under the API rate limit |
| `llm.max_attempts`, `backoff_*` | 6, 2 s → 60 s | Retry policy for 429 and server errors |
| `llm.effort.*` | low for router, query, grader, judge; medium for answers | Simple decisions need little reasoning |
| `agents.max_grader_loops` | 1 | At most one extra search |
| `agents.max_sub_questions` | 4 | Bounds the number of searches |
| `evaluation.retrieval_k` | 5 | The k of hit@k and recall@k |
| `benchmark.sample_seed`, `queries_per_type` | 42, 50 | Fixed, stratified 200-question sample |

---

## 10. Design choices and why

| Choice | Reason | Alternative we did not take |
|---|---|---|
| Two corpora, one ingestion code | MultiHop-RAG has ground truth; BBC is required by the catalogue | Separate code per corpus |
| Word-based chunks | Simple to explain, no tokenizer dependency | Token-based or sentence-based chunks |
| Our own embeddings passed to Chroma | Chroma never downloads a second model; full control | Chroma's default embedding function |
| Hybrid + RRF | Keywords and meaning catch different passages; RRF needs no score normalisation | Weighted sum of normalised scores |
| Cross-encoder after RRF | Precise but slow: only on ~60 candidates | Cross-encoder on everything (too slow) |
| Same retriever and same answer prompt for B2 and agents | Isolates the effect of the agents | Tuning the agents' prompts separately |
| Router → B2 path | Simple questions should not pay for the agents | Always the full pipeline (that is the "no router" ablation) |
| Max 1 grader loop | One reformulation recovers most missing evidence; more multiplies cost | Unlimited loops |
| Normalised match before the judge | Free, exact, reproducible for short answers | Judge everything |
| Cache instead of temperature 0 | The model accepts no temperature; the cache makes reruns identical | – |
| Document-level retrieval metrics | The benchmark's evidence is a list of articles | Chunk-level metrics |
| Haiku 5.5 with low/medium effort | Low cost per question, enough quality | A larger model |

---

## 11. Results of the first run

Run `first-100`: 100 MultiHop-RAG questions (25 per type), one run. Source: `results/summary.csv` and
`results/paired_first-100_multihop_b2_vs_multi_agent.csv` (also in the README, generated from these files).

| System | Accuracy | Recall@5 | Citation acc. | Faithfulness | False abstention | LLM calls | Latency |
|---|---|---|---|---|---|---|---|
| B0 | 0.43 | – | – | – | 0.68 | 1.00 | 2.1 s |
| B1 | 0.61 | 0.55 | 0.46 | 0.94 | 0.45 | 1.00 | 2.3 s |
| B2 | 0.66 | 0.61 | 0.53 | 0.94 | 0.41 | 1.00 | 3.7 s |
| Multi-agent | 0.80 | 0.74 | 0.74 | 0.97 | 0.19 | 4.45 | 14.9 s |

Accuracy per type (B2 → multi-agent): comparison 0.40 → 0.72, inference 0.80 → 0.92,
temporal 0.44 → 0.56, null 1.00 → 1.00.

How to read it:

1. **Where:** the gain is significant on comparison questions (8 wins, 0 losses, p = 0.008) and overall
   (15 wins, 1 loss, p = 0.0005); inference and temporal gains are too small to separate from chance.
2. **Why:** B2's errors are mostly **abstentions** (31 of its 34 wrong answers on answerable questions):
   one search for a two-article question often brings only one article. Searching each sub-question
   finds more evidence (recall@5 0.61 → 0.74), while the grader gives the answer step *fewer* passages
   (4.6 on average vs 8) — so the gain is not "more context".
3. **Cost:** about 4.5 calls, 3.8× input tokens and 4× latency per question.
4. **Router:** it sent 97 of 100 MultiHop questions to the complex path (these questions are multi-document
   by design); the B2 shortcut matters more on BBC single-document questions.
5. **B0** reaches 0.80 on inference without retrieval: the model already knows some of these 2023 news
   stories (contamination), so B0 is not a pure "no knowledge" floor.

Still to run: the other 100 questions, the three ablations, three repeated runs (mean ± standard
deviation), and the BBC test set.

---

## 12. Questions the professor may ask, with answers

**Why RAG and not just a bigger LLM?**
A bigger model still does not know our documents, cannot cite them, and can invent facts. B0 shows this:
it abstains on 68% of answerable questions and answers some null questions anyway.

**Why both BM25 and embeddings?**
They fail on different questions. Embeddings miss exact names and rare words; BM25 misses paraphrases. B2
(hybrid + rerank) beats B1 (dense only) on hit@5 (0.91 vs 0.85) and MRR (0.75 vs 0.61).

**Why RRF instead of adding the scores?**
BM25 and cosine scores are on different scales; adding them needs a normalisation and a weight to tune.
RRF only uses ranks, has one constant (60), and rewards passages found by both searches.

**Why rerank after fusion and not before?**
The cross-encoder is precise but slow (it reads question and passage together). Running it on ~60
candidates instead of 9,010 chunks keeps it fast on a CPU.

**Is the comparison between B2 and the agents fair?**
Yes on the parts we control: same index, same retriever function, identical answer prompt (checked by a
test), same model and effort for the answer. The agents do use more LLM calls; we report that cost.

**How do you know the gain is not luck?**
Paired sign test on the same questions: 15 wins vs 1 loss, p ≈ 0.0005. Per type only comparison is
significant. Three repeated runs are planned.

**Why no temperature 0 for reproducibility?**
Claude Haiku 5.5 rejects the temperature parameter. Reproducibility comes from the on-disk cache (same
request → same saved answer) and from repeated runs to measure variation.

**What is an ablation and why three?**
Removing one agent at a time (router, query, grader) shows which agent causes the gain. If accuracy drops
when the query agent is removed, the sub-questions are what matter.

**Can you trust an LLM judge?**
We limit it: normalised matching decided 99% of the answers in `first-100`; the judge's prompts are fixed
and its verdicts saved for inspection. Limitation: the judge is the same model as the systems, which
can favour its own style — stated in the README limits.

**Why does the router almost never choose "simple"?**
MultiHop-RAG questions are built to need several articles, so "complex" is usually correct. The router's
value is on BBC single-document questions, where it saves calls (2 instead of 4).

**What happens if the API rate limit is hit?**
`call_claude` waits between requests (50 per minute), and on HTTP 429 or server errors waits 2, 4, 8 … s
(or the server's `retry-after`) up to 6 attempts. Because every reply is cached, an interrupted run
resumes without redoing finished calls.

**Why does `config` become `settings` in the agent functions?**
LangGraph passes its own run configuration to any node parameter named `config`; renaming avoids a clash.

**Why chunk by words rather than tokens?**
Simpler to explain and no extra dependency; we measured that 99% of 150-word chunks fit the model's
256 word-piece limit.

**What are the main limitations?**
One run with 25 questions per type; the judge is the same model; B0 shows the model knows part of the
news (contamination); all retrieval systems abstain on every null question, so null questions do not
separate them; BBC text is lowercased with no titles; latency depends on the laptop and network.

**What would you do with more time?**
Run the ablations and the repeated runs; evaluate on the validated BBC set; try a stronger answer model to
see whether B2's over-abstention shrinks; compare with a "B2 with more passages" control.
