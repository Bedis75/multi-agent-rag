# Code map

Updated at the end of Phase 5 (prototype and documentation). Checked against the code: every source file is listed and every function named here exists.

## Files

| Path | What it does | Main functions |
|---|---|---|
| `run.py` | Simple commands: `index`, `eval-smoke`, `eval-full`, `app`, `results` | `main`, `build_index`, `evaluate_smoke`, `evaluate_full`, `evaluate_collection`, `start_app`, `run_module` |
| `README.md` | Installation, commands, generated results tables, design choices, limits | (documentation) |
| `report/main.tex` (+ `chapters/`, `figures/`, `extraits/`) | Rapport LaTeX en français (46 pages) ; `extraits/` contient les consignes et une trace extraites du code et des résultats ; compiler avec `latexmk -pdf main.tex` | (documentation) |
| `PROJECT_GUIDE.md` | Study guide: glossary, core ideas (RAG, BM25, RRF, reranking, agents, metrics), architecture, data formats, results, likely questions | (documentation) |
| `app/streamlit_app.py` | Streamlit page: sidebar (Data: collection, Model: system or Compare), top bar with dark mode switch, example chips, question form, result, recent questions | `main`, `draw_sidebar`, `draw_top_bar`, `draw_question_box`, `use_example`, `run_question`, `draw_result`, `draw_single_result`, `draw_history`, `get_resources`, `count_articles` |
| `app/results_view.py` | Shows one result: answer block with citation tags, cost figures, source cards, step graph and step details | `show_answer`, `highlight_citations`, `show_cost`, `show_sources`, `show_source_card`, `show_trace`, `trace_graph`, `show_agent_decisions` |
| `app/theme.py` | Light and dark palettes; sets Streamlit's theme colours and the page CSS for the chosen mode (kept in the URL) | `apply_theme`, `current_mode`, `switch_mode` |
| `app/examples.py` | Texts shown in the app: example questions (checked against the articles), collection notes, method descriptions | `example_label` |
| `.streamlit/config.toml` | Turns off the Streamlit file watcher (it crashes on PyTorch); minimal toolbar; starting (light) theme | (settings only) |
| `config.yaml` | All settings: paths, corpora, cleaning, chunking, models, index, benchmark sample | (settings only) |
| `requirements.txt` | Exact versions of every package (direct and transitive); pulls CPU torch from the PyTorch index | (pins only) |
| `pytest.ini` | Lets the tests import `src` from the project root | (settings only) |
| `.gitignore` | Keeps `.env`, `data/`, `index/`, `cache/` and `.venv/` out of git | (patterns only) |
| `eval/questions_multihop.jsonl` | The fixed 200-question benchmark sample (50 per type, seed 42) | (data) |
| `src/config.py` | Loads `config.yaml` and resolves paths from the project root | `load_config`, `project_path` |
| `src/jsonl_files.py` | Reads and writes JSON and JSONL files | `write_jsonl`, `read_jsonl`, `append_jsonl`, `write_json` |
| `src/llm_client.py` | The only function that calls Claude: throttle, retry with backoff, on-disk cache | `call_claude`, `send_with_retries`, `wait_for_throttle`, `build_request` |
| `src/answer_format.py` | Formats passages for the prompt and parses the `ANSWER:` / `EXPLANATION:` reply | `format_passages`, `parse_answer`, `extract_cited_doc_ids` |
| `src/trace.py` | One trace entry per pipeline step, and the cost summary of a question | `make_step`, `summarize_cost`, `passages_for_record` |
| `src/record.py` | Builds the per-question output record every system returns | `build_record` |
| `src/json_reply.py` | Reads the JSON object in a Claude reply (router, query, grader, question generator) | `parse_json_reply` |
| `src/agents/state.py` | The `AgentState` passed between LangGraph nodes | `AgentState`, `initial_state` |
| `src/agents/router_agent.py` | Router agent: simple or complex (prompt `ROUTER_PROMPT`) | `classify_question` |
| `src/agents/query_agent.py` | Query agent: splits into at most 4 sub-questions (prompt `QUERY_PROMPT`) | `split_question`, `read_sub_questions` |
| `src/agents/retrieval_agent.py` | Retrieval agent: B2 retriever per query, interleaved, deduplicated (no LLM) | `retrieve_for_queries`, `interleave_rankings`, `append_new_passages` |
| `src/agents/grader_agent.py` | Grader agent: keeps relevant passages, judges sufficiency, may ask one new query (prompt `GRADER_PROMPT`) | `grade_evidence`, `read_relevant_passages`, `choose_next_step` |
| `src/agents/answer_agent.py` | Answer agent: answers from retained passages with citations (prompt `ANSWER_PROMPT`, same rules as B2) | `write_answer` |
| `src/agents/graph.py` | Builds the LangGraph graph and the full system plus 3 ablations | `build_agent_graph`, `run_agent_graph`, `answer_with_b2_path`, `answer_multi_agent`, `answer_without_router`, `answer_without_query_agent`, `answer_without_grader` |
| `src/retrieval/passage.py` | The common shape of a retrieved passage | `make_passage` |
| `src/retrieval/fusion.py` | Reciprocal Rank Fusion of several rankings | `fuse_rankings` |
| `src/retrieval/reranker.py` | Cross-encoder reranking on CPU | `load_reranker`, `rerank_passages` |
| `src/retrieval/retriever.py` | Loads all retrieval resources once; dense retriever (B1) and hybrid + rerank retriever (B2, agents) | `load_retrieval_resources`, `retrieve_dense`, `retrieve_hybrid_reranked` |
| `src/baselines/b0_llm_only.py` | B0: one Claude call, no retrieval (prompt `LLM_ONLY_PROMPT`) | `answer_b0` |
| `src/baselines/rag_answer.py` | The generation call shared by B1 and B2 (prompt `RAG_ANSWER_PROMPT`) | `write_rag_answer` |
| `src/baselines/b1_naive_rag.py` | B1: dense retrieval + one generation call | `answer_b1` |
| `src/baselines/b2_hybrid_rerank.py` | B2: BM25 + dense, RRF, rerank + one generation call | `answer_b2` |
| `src/eval/run_systems.py` | Runs systems on a question set, prints the call estimate, saves raw outputs, resumes | `run_evaluation`, `run_system`, `select_questions`, `print_estimate` |
| `src/eval/answer_matching.py` | Normalised answer matching; says when it cannot decide | `normalize_answer`, `match_answer`, `is_abstention`, `yes_no_value` |
| `src/eval/retrieval_metrics.py` | Hit@k, recall@k, reciprocal rank, citation accuracy (document level) | `hit_at_k`, `recall_at_k`, `reciprocal_rank`, `citation_accuracy` |
| `src/eval/judge.py` | LLM judge with fixed prompts `ANSWER_JUDGE_PROMPT` and `FAITHFULNESS_JUDGE_PROMPT` | `judge_answer`, `judge_faithfulness`, `cited_passages` |
| `src/eval/score_run.py` | Scores every record of a run; saves `scores/` and `judgments/` in the run folder | `score_run`, `score_record`, `score_answer`, `score_retrieval`, `count_judge_calls` |
| `src/eval/summarize.py` | Aggregates all scores into `results/summary.csv` (per run, collection, system, query type, plus "all") | `build_summary_rows`, `summarize_group`, `read_all_scores`, `write_summary_csv` |
| `src/eval/plots.py` | Accuracy per system and type; accuracy versus LLM calls and latency | `plot_accuracy_by_type`, `plot_accuracy_versus_cost` |
| `src/eval/evaluate.py` | Entry point: score a run, rebuild the summary CSV, draw the plots | `evaluate_run` |
| `src/eval/paired_comparison.py` | Same-question comparison of two systems with an exact sign test → `results/paired_*.csv` | `compare_systems`, `compare_group`, `sign_test_p_value` |
| `src/eval/results_table.py` | Rewrites the README results tables from `results/summary.csv` and the paired CSV | `update_readme`, `build_results_section`, `overall_table`, `accuracy_by_type_table`, `paired_table` |
| `src/eval/review_bbc_drafts.py` | Writes the BBC review sheet; copies validated drafts to `eval/questions_bbc.jsonl` | `write_review_sheet`, `finalize_validated` |
| `src/eval/generate_bbc_questions.py` | Generates the 40 BBC draft questions for human review (three prompts at the top) | `build_bbc_draft`, `generate_drafts`, `generate_one`, `find_related_article` |
| `eval/questions_bbc_draft.jsonl` | 40 BBC draft questions (15 single-doc, 15 multi-doc, 10 unanswerable), NOT for evaluation | (data) |
| `results/runs/<run>/<collection>_<system>.jsonl` | Raw per-question outputs of one run | (data) |
| `results/runs/<run>/scores/<collection>_<system>.jsonl` | Per-question metrics of one system | (data) |
| `results/runs/<run>/judgments/<collection>_<system>.jsonl` | The judge verdicts behind those metrics (with raw replies) | (data) |
| `results/summary.csv` | One row per run, collection, system and query type, rebuilt from every scores file | (data) |
| `results/paired_<run>_<collection>_<a>_vs_<b>.csv` | Paired comparison table per query type | (data) |
| `results/plots/` | `<run>_<collection>_accuracy_by_type.png`, `<run>_<collection>_accuracy_vs_cost.png` | (data) |
| `results/runs/<run>/traces/<collection>_<system>/<question_id>.jsonl` | Trace of one question: one line per step (input, output, tokens, duration) | (data) |
| `src/ingestion/load_multihop.py` | Reads MultiHop-RAG `corpus.json` into our article format | `load_multihop_articles`, `make_multihop_doc_id` |
| `src/ingestion/load_bbc.py` | Reads the two BBC News CSV files into our article format | `load_bbc_articles`, `load_bbc_file` |
| `src/ingestion/clean.py` | Cleans texts; removes empty, too short and duplicate articles | `clean_text`, `clean_articles`, `build_cleaning_report` |
| `src/ingestion/chunk.py` | Splits articles into overlapping word windows | `split_into_windows`, `chunk_documents` |
| `src/ingestion/prepare_corpus.py` | Load, clean, chunk one corpus and save each step in `data/processed/` | `prepare_corpus`, `load_raw_articles`, `load_chunks` |
| `src/retrieval/sqlite_check.py` | Stops with a clear message if sqlite3 is older than 3.35 | `require_sqlite_version` |
| `src/retrieval/fingerprint.py` | Hash of the chunks (and model name) so indexes rebuild only when needed | `fingerprint_chunks` |
| `src/retrieval/embedder.py` | Loads the Sentence Transformers model; embeds chunks and questions | `load_embedding_model`, `embed_texts`, `embed_query` |
| `src/retrieval/dense_index.py` | Writes and searches the ChromaDB collection (our own vectors only) | `open_chroma_client`, `dense_index_is_current`, `write_dense_index`, `search_dense` |
| `src/retrieval/bm25_index.py` | Builds, saves and searches the BM25 index | `tokenize`, `build_bm25_index`, `bm25_index_is_current`, `search_bm25` |
| `src/build_index.py` | Entry point: prepares both corpora and builds both indexes | `build_all_indexes`, `build_dense_if_needed`, `build_bm25_if_needed` |
| `src/eval/sample_questions.py` | Draws the fixed stratified 200-question MultiHop-RAG sample | `build_benchmark_sample`, `convert_query`, `sample_per_type` |
| `notebooks/01_data_preparation.ipynb` | Documents both corpora and the chunking choice | (notebook) |
| `tests/test_ingestion.py` | Tests loading, cleaning and chunking | |
| `tests/test_indexes.py` | Tests BM25, fingerprints and the Chroma index on fake data | |
| `tests/test_sample_questions.py` | Tests the stratified sample and evidence mapping | |
| `tests/test_metrics.py` | Tests answer matching, retrieval metrics, citation accuracy and the summary | |
| `tests/test_agents.py` | Tests the graph with a fake Claude: simple path, grader loop limit, ablations, merging | |
| `tests/test_phase2.py` | Tests RRF, answer parsing, the Claude client (fake API: 429 retry, cache) and question selection | |

## Important functions

| Function | File | Inputs | Output | What it does |
|---|---|---|---|---|
| `load_config` | `src/config.py` | path to config.yaml | dict | Reads all settings |
| `load_multihop_articles` | `src/ingestion/load_multihop.py` | path to corpus.json | list of articles | One article per news item, `doc_id` = `mh-<position>` |
| `load_bbc_articles` | `src/ingestion/load_bbc.py` | BBC folder | list of articles | One article per CSV row, `doc_id` = `bbc-<ArticleId>` |
| `clean_text` | `src/ingestion/clean.py` | text | text | Unicode NFKC, control characters to spaces, whitespace collapsed |
| `clean_articles` | `src/ingestion/clean.py` | articles, min_words | kept articles, report | Removes empty, short and duplicate articles and says which |
| `split_into_windows` | `src/ingestion/chunk.py` | text, size, overlap | list of texts | Overlapping word windows |
| `chunk_documents` | `src/ingestion/chunk.py` | articles, size, overlap | list of chunks | Chunks with `chunk_id` = `<doc_id>#<position>` and metadata |
| `prepare_corpus` | `src/ingestion/prepare_corpus.py` | corpus name, config | list of chunks | Load, clean, chunk, save to `data/processed/` |
| `fingerprint_chunks` | `src/retrieval/fingerprint.py` | chunks, extra setting | hex string | SHA-256 of chunk ids and texts |
| `embed_texts` | `src/retrieval/embedder.py` | model, texts, batch size | list of vectors | Unit-length embeddings on CPU |
| `embed_query` | `src/retrieval/embedder.py` | model, question | vector | Embeds one question |
| `dense_index_is_current` | `src/retrieval/dense_index.py` | client, name, fingerprint | bool | True if the collection matches the chunks |
| `write_dense_index` | `src/retrieval/dense_index.py` | client, name, chunks, vectors, fingerprint, batch size | None | Replaces the collection (cosine space, no Chroma embedding function) |
| `search_dense` | `src/retrieval/dense_index.py` | collection, query vector, k | list of hits | Top-k chunks by cosine similarity |
| `build_bm25_index` | `src/retrieval/bm25_index.py` | chunks, fingerprint | dict | BM25Okapi over the tokenized chunks |
| `search_bm25` | `src/retrieval/bm25_index.py` | BM25 index, query, k | list of hits | Top-k chunks by BM25 score |
| `build_all_indexes` | `src/build_index.py` | none | None | Runs the whole Phase 1 for every corpus |
| `sample_per_type` | `src/eval/sample_questions.py` | questions, per type, seed | list of questions | Fixed-seed stratified sample with `rank_in_type` |
| `call_claude` | `src/llm_client.py` | system prompt, user message, effort, config | dict (text, stop_reason, tokens, duration, from_cache) | Cached, throttled, retried Claude call; never sends temperature/top_p/top_k |
| `send_with_retries` | `src/llm_client.py` | request, llm settings | Message | Exponential backoff (or retry-after) on 429, 5xx and network errors |
| `fuse_rankings` | `src/retrieval/fusion.py` | list of rankings, rrf_k | list of passages | Score = sum of 1/(rrf_k + rank) |
| `rerank_passages` | `src/retrieval/reranker.py` | reranker, query, passages, top_n | list of passages | Cross-encoder scores, best top_n |
| `retrieve_dense` | `src/retrieval/retriever.py` | resources, query, config | list of passages | Top `final_passages` by embedding similarity |
| `retrieve_hybrid_reranked` | `src/retrieval/retriever.py` | resources, query, config | list of passages | 30 dense + 30 BM25 → RRF → rerank → top `final_passages` |
| `write_rag_answer` | `src/baselines/rag_answer.py` | question, passages, config | parsed answer, raw text, trace step | One Claude call answering only from passages with `[doc_id]` citations |
| `parse_answer` | `src/answer_format.py` | reply text | dict (short_answer, explanation, cited_doc_ids) | Reads the fixed reply format |
| `build_record` | `src/record.py` | system, question, passages, parsed answer, raw text, trace | dict | Output record with cost fields from the trace |
| `classify_question` | `src/agents/router_agent.py` | state, settings | state update (route, trace) | One low-effort call; unreadable reply → complex |
| `split_question` | `src/agents/query_agent.py` | state, settings | state update (sub_questions, pending_queries, trace) | One low-effort call; falls back to the question itself |
| `retrieve_for_queries` | `src/agents/retrieval_agent.py` | state, resources, settings | state update (passages, retained_passages, trace) | `retrieve_hybrid_reranked` per pending query, merged after earlier passages |
| `grade_evidence` | `src/agents/grader_agent.py` | state, settings | state update (retained_passages, next_step, maybe pending_queries and loops_done) | One low-effort call; at most `max_grader_loops` new searches |
| `write_answer` | `src/agents/answer_agent.py` | state, settings | state update (answer fields, trace) | One medium-effort call on the retained passages |
| `build_agent_graph` | `src/agents/graph.py` | resources, config, three flags | compiled LangGraph | Wires the nodes; a flag set to False removes that agent |
| `run_agent_graph` | `src/agents/graph.py` | system name, question, resources, config, flags | record | Invokes the graph and builds the output record (+ route, sub-questions, loops, candidates) |
| `match_answer` | `src/eval/answer_matching.py` | predicted, gold | True, False or None | Equal after normalisation, same yes/no, both abstain, or gold phrase inside prediction; None → judge |
| `judge_answer` | `src/eval/judge.py` | question, predicted, gold, config | dict (correct, reason, raw) | Called only when `match_answer` returns None |
| `judge_faithfulness` | `src/eval/judge.py` | record, config | dict (faithfulness, claims, raw) | Share of the explanation's claims supported by the cited passages |
| `score_record` | `src/eval/score_run.py` | record, config | scores, judgment | All metrics of one question |
| `build_summary_rows` | `src/eval/summarize.py` | per-question scores | summary rows | Means per group; abstention rate on null and false abstention on the rest |
| `evaluate_run` | `src/eval/evaluate.py` | run name, collection | summary rows of the run | Score → summary CSV → plots |
| `run_evaluation` | `src/eval/run_systems.py` | collection, systems, limit, run name, dry_run | None | Prints the estimate; unless dry run, loads once, runs each system, saves one line per question and one trace file |
| `sign_test_p_value` | `src/eval/paired_comparison.py` | wins of A, wins of B | p-value | Exact two-sided sign test on the questions only one system got right |
| `update_readme` | `src/eval/results_table.py` | run name, collection | None | Replaces the text between the README result markers |

## Pipelines

### Index build (`python -m src.build_index`), for each corpus

1. `load_config`
2. `load_embedding_model`
3. `prepare_corpus` → `load_raw_articles` → `clean_articles` → `write_json` (report) → `write_jsonl` (articles) → `chunk_documents` → `write_jsonl` (chunks)
4. `build_dense_if_needed` → `fingerprint_chunks` → `dense_index_is_current` → (if not current) `embed_texts` → `write_dense_index`
5. `build_bm25_if_needed` → `fingerprint_chunks` → `bm25_index_is_current` → (if not current) `build_bm25_index` → `save_bm25_index`

### Benchmark sample (`python -m src.eval.sample_questions`)

1. `load_config`
2. `load_multihop_articles` → `map_url_to_doc_id`
3. `convert_query` for each raw query (evidence URLs → `doc_id`)
4. `sample_per_type` → `write_jsonl` to `eval/questions_multihop.jsonl`

### B0 (one question)

1. `answer_b0` → `call_claude` (prompt `LLM_ONLY_PROMPT`) → `parse_answer` → `make_step` → `build_record`

### B1 (one question)

1. `answer_b1` → `retrieve_dense` → `embed_query` → `search_dense` (top 8) → `make_step`
2. `write_rag_answer` → `format_passages` → `call_claude` (prompt `RAG_ANSWER_PROMPT`) → `parse_answer` → `make_step`
3. `build_record` → `summarize_cost`

### B2 (one question)

1. `answer_b2` → `retrieve_hybrid_reranked` → `embed_query` → `search_dense` (top 30) and `search_bm25` (top 30) → `fuse_rankings` (RRF) → `rerank_passages` (top 8) → `make_step`
2. `write_rag_answer` → `format_passages` → `call_claude` (prompt `RAG_ANSWER_PROMPT`) → `parse_answer` → `make_step`
3. `build_record` → `summarize_cost`

### Running systems (`python -m src.eval.run_systems ...`)

1. `load_config` → `load_questions` → `select_questions` → `print_estimate`
2. `load_retrieval_resources` (embedding model, reranker, Chroma collection, BM25 index)
3. `run_system` for each system → `answered_question_ids` (resume) → `answer_b0` / `answer_b1` / `answer_b2` → `append_jsonl`

### Multi-agent (one question, `answer_multi_agent`)

1. `run_agent_graph` → `build_agent_graph` → `initial_state` → `graph.invoke`
2. `classify_question` (router agent) → `call_claude` (`ROUTER_PROMPT`) → `parse_json_reply`
3. If **simple**: `answer_with_b2_path` → `retrieve_hybrid_reranked` → `write_rag_answer` → end (identical to B2)
4. If **complex**: `split_question` (query agent) → `call_claude` (`QUERY_PROMPT`) → `read_sub_questions`
5. `retrieve_for_queries` (retrieval agent) → `retrieve_hybrid_reranked` per sub-question → `interleave_rankings` → `append_new_passages`
6. `grade_evidence` (grader agent) → `call_claude` (`GRADER_PROMPT`) → `read_relevant_passages` → `choose_next_step`
   - `retrieve`: back to step 5 with the reformulated query (at most `agents.max_grader_loops` = 1 time), then step 6 again
   - `answer`: continue
7. `write_answer` (answer agent) → `call_claude` (`ANSWER_PROMPT`) → `parse_answer`
8. `build_record` → `summarize_cost`; the runner writes the trace with `write_jsonl`

### Ablations

- `answer_without_router`: steps 4–8 for every question (no step 2–3)
- `answer_without_query_agent`: step 4 skipped; the question itself is the only query
- `answer_without_grader`: step 6 skipped; all retrieved passages go to step 7

### Evaluation (`python -m src.eval.evaluate --run-name <run> --collection <c>`)

1. `evaluate_run` → `load_config`
2. `score_run` → `output_files` → `count_judge_calls` (printed) → for each record `score_record`:
   - `score_answer` → `match_answer` → (only if None) `judge_answer`
   - `needs_faithfulness` → `judge_faithfulness` → `cited_passages`
   - `citation_accuracy`, `score_retrieval` → `hit_at_k`, `recall_at_k`, `reciprocal_rank` on `candidate_doc_ids`
   - `write_jsonl` to `scores/` and `judgments/`
3. `read_all_scores` → `build_summary_rows` → `group_scores` → `summarize_group` → `write_summary_csv`
4. `rows_of_run` → `plot_accuracy_by_type`, `plot_accuracy_versus_cost`

### Prototype (`python run.py app`), one question

1. `main` → `current_mode` → `apply_theme` → `draw_sidebar` (collection, system) → `draw_top_bar` (dark mode switch → `switch_mode`) → `draw_question_box` (example chips → `use_example`)
2. `run_question` → `get_resources` (cached once per corpus with `st.cache_resource`) → `answer_b2` and/or `answer_multi_agent` (the pipelines above); the result is kept in `st.session_state`
3. `draw_result` → `draw_single_result` (one or two columns) → `show_answer` → `show_cost` → tabs: `show_sources`, `show_trace` (`trace_graph`), method
4. `draw_history`

### Commands (`run.py`)

- `index`: `src.build_index`, then `src.eval.sample_questions`
- `eval-smoke`: `evaluate_collection` on 10 questions → `src.eval.run_systems` → `src.eval.evaluate` → `src.eval.paired_comparison`
- `eval-full`: `src.eval.run_systems --dry-run` (estimate) → confirmation → `evaluate_collection` for MultiHop-RAG and, if validated, BBC
- `results`: `src.eval.results_table`
