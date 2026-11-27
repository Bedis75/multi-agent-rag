"""Streamlit prototype: ask B2, the multi-agent system, or both side by side; inspect sources and steps.

Run with: python run.py app   (or: streamlit run app/streamlit_app.py)
"""

import sys
from pathlib import Path

# Streamlit runs this file directly, so the project root must be added for `import src...` to work.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

from app.examples import COLLECTION_NOTES, EXAMPLE_QUESTIONS, METHODS, SYSTEM_NOTES, example_label  # noqa: E402
from app.results_view import show_answer, show_cost, show_sources, show_trace  # noqa: E402
from app.theme import PALETTES, apply_theme, current_mode, switch_mode  # noqa: E402
from src.agents.graph import answer_multi_agent  # noqa: E402
from src.baselines.b2_hybrid_rerank import answer_b2  # noqa: E402
from src.config import load_config, project_path  # noqa: E402
from src.retrieval.retriever import load_retrieval_resources  # noqa: E402

COLLECTIONS = {"BBC News": "bbc", "MultiHop-RAG": "multihop"}
SYSTEMS = {"Multi-agent": answer_multi_agent, "B2": answer_b2}
COMPARE_MODE = "Compare"


@st.cache_resource
def get_config() -> dict:
    """Load config.yaml once."""
    return load_config()


@st.cache_resource
def get_resources(corpus_name: str) -> dict:
    """Load the embedding model, reranker and both indexes of a corpus once for the whole server."""
    return load_retrieval_resources(corpus_name, get_config())


@st.cache_data
def count_articles(corpus_name: str) -> int:
    """Number of cleaned articles in a collection (lines of its processed file)."""
    path = project_path(get_config()["paths"]["processed_dir"]) / f"{corpus_name}_articles.jsonl"
    with open(path, encoding="utf-8") as articles_file:
        return sum(1 for _ in articles_file)


def use_example(collection: str, labels: list[str]) -> None:
    """Example chip callback: copy the chosen example into the question box and ask it."""
    chosen = st.session_state[f"examples-{collection}"]
    if chosen is not None:
        st.session_state["question"] = EXAMPLE_QUESTIONS[collection][labels.index(chosen)]
        st.session_state["auto_run"] = True
        st.session_state[f"examples-{collection}"] = None


def draw_top_bar(mode: str) -> None:
    """Project name and context on the left, the dark mode switch on the right."""
    name_column, switch_column = st.columns([6, 1], vertical_alignment="center")
    name_column.markdown('<div class="topbar-name">NewsQA</div><div class="topbar-sub">Question answering over '
                         'news collections · single-pass RAG (B2) and multi-agent RAG</div>', unsafe_allow_html=True)
    switch_column.toggle("Dark mode", value=mode == "dark", key="dark_mode", on_change=switch_mode)
    st.divider()


def draw_sidebar() -> tuple[str, str]:
    """Data and model choices in the sidebar; returns the collection code and the system mode."""
    st.sidebar.markdown('<div class="section-label">Data</div>', unsafe_allow_html=True)
    captions = [f"{COLLECTION_NOTES[code]} · {count_articles(code):,} articles" for code in COLLECTIONS.values()]
    label = st.sidebar.radio("Collection", list(COLLECTIONS), captions=captions, key="collection")
    st.sidebar.markdown('<div class="section-label">Model</div>', unsafe_allow_html=True)
    mode = st.sidebar.radio("System", list(SYSTEMS) + [COMPARE_MODE], key="system", captions=SYSTEM_NOTES)
    return COLLECTIONS[label], mode


def draw_question_box(collection: str) -> tuple[str, bool]:
    """Example chips, then the question field and the Ask button; returns the question and whether to run it."""
    labels = [example_label(collection, index) for index in range(len(EXAMPLE_QUESTIONS[collection]))]
    st.pills("Examples", labels, key=f"examples-{collection}", on_change=use_example, args=(collection, labels))
    with st.form("ask", border=False):
        field_column, button_column = st.columns([8, 1], vertical_alignment="bottom")
        question = field_column.text_input("Question", key="question", placeholder="Ask about the selected collection")
        submitted = button_column.form_submit_button("Ask", type="primary", use_container_width=True)
    return question.strip(), submitted or st.session_state.pop("auto_run", False)


def run_question(question: str, collection: str, mode: str) -> None:
    """Run the chosen system (or both), keep the results and add the question to the history."""
    labels = list(SYSTEMS) if mode == COMPARE_MODE else [mode]
    resources = get_resources(collection)
    records = {}
    for label in reversed(labels):
        with st.spinner(f"Running {label}…"):
            records[label] = SYSTEMS[label](question, resources, get_config())
    st.session_state["result"] = {"mode": mode, "records": records}
    st.session_state.setdefault("history", []).append({"question": question, "answer": records[labels[0]]["short_answer"]})


def draw_single_result(label: str, record: dict, palette: dict) -> None:
    """Answer, cost figures, then tabs for sources, steps and method."""
    show_answer(record)
    show_cost(record)
    sources_tab, steps_tab, method_tab = st.tabs(["Sources", "Steps", "Method"])
    with sources_tab:
        show_sources(record)
    with steps_tab:
        show_trace(record, palette)
    with method_tab:
        st.write(METHODS[label])


def draw_result(palette: dict) -> None:
    """Show the last result: one system full width, or both systems in two columns."""
    result = st.session_state.get("result")
    if result is None:
        return
    if result["mode"] != COMPARE_MODE:
        draw_single_result(result["mode"], result["records"][result["mode"]], palette)
        return
    for column, (label, record) in zip(st.columns(2, gap="large"), result["records"].items()):
        with column:
            st.markdown(f'<div class="column-title">{label}</div>', unsafe_allow_html=True)
            draw_single_result(label, record, palette)


def draw_history() -> None:
    """The last questions asked and their short answers."""
    history = st.session_state.get("history", [])
    with st.expander(f"Recent questions ({len(history)})"):
        for item in reversed(history[-10:]):
            st.markdown(f"**{item['answer']}** — {item['question']}")


def main() -> None:
    """Draw the page: sidebar choices, then top bar, question, result, history."""
    st.set_page_config(page_title="NewsQA", page_icon="📰", layout="wide",
                       initial_sidebar_state="expanded")
    mode = current_mode()
    apply_theme(mode)
    collection, system_mode = draw_sidebar()
    draw_top_bar(mode)
    question, should_run = draw_question_box(collection)
    if should_run and question:
        run_question(question, collection, system_mode)
    draw_result(PALETTES[mode])
    draw_history()


main()
