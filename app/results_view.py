"""How one system's result is shown: answer block, cost figures, source cards and the step trace."""

import html
import re

import streamlit as st

from src.answer_format import DOC_ID_PATTERN
from src.eval.answer_matching import is_abstention

STEP_LABELS = {
    "router_agent": "Router", "query_agent": "Query agent", "retrieval_agent": "Retrieval agent",
    "grader_agent": "Grader", "answer_agent": "Answer agent", "retrieve_hybrid_reranked": "Hybrid search + rerank",
    "retrieve_dense": "Dense search", "write_rag_answer": "Answer (B2)", "write_llm_only_answer": "Answer (no retrieval)",
}


def highlight_citations(explanation: str) -> str:
    """Escape the explanation as HTML, then show each [doc_id] as a small tag."""
    return re.sub(r"\[([^\]]+)\]", replace_citation, html.escape(explanation))


def replace_citation(match: re.Match) -> str:
    """Tag for a bracket that holds doc_ids; other brackets stay as they are."""
    doc_ids = [part.strip() for part in match.group(1).split(",")]
    if not all(DOC_ID_PATTERN.match(doc_id) for doc_id in doc_ids):
        return match.group(0)
    return " ".join(f'<span class="cite">{doc_id}</span>' for doc_id in doc_ids)


def show_answer(record: dict) -> None:
    """The short answer and the explanation, marked when the sources did not contain the answer."""
    not_found = is_abstention(record["short_answer"])
    status = "Not found in the sources" if not_found else "Answer"
    block_class = "answer not-found" if not_found else "answer"
    st.markdown(
        f'<div class="{block_class}"><div class="answer-status">{status}</div>'
        f'<div class="answer-short">{html.escape(record["short_answer"])}</div>'
        f'<div class="answer-text">{highlight_citations(record["explanation"])}</div></div>',
        unsafe_allow_html=True,
    )


def show_cost(record: dict) -> None:
    """One row of figures: LLM calls, tokens, latency and passages used."""
    figures = [
        (str(record["llm_calls"]), "LLM calls"),
        (f"{record['input_tokens']:,} / {record['output_tokens']:,}", "tokens in / out"),
        (f"{record['latency_seconds']:.1f} s", "latency"),
        (str(len(record["passages"])), "passages used"),
    ]
    cells = "".join(f'<div><div class="stat-value">{value}</div><div class="stat-label">{label}</div></div>'
                    for value, label in figures)
    st.markdown(f'<div class="stats">{cells}</div>', unsafe_allow_html=True)


def show_source_card(doc_id: str, passages: list[dict]) -> None:
    """One bordered card per cited document, with its passages."""
    with st.container(border=True):
        first = passages[0] if passages else {"title": "", "source": "", "date": ""}
        # BBC articles have no title in the Kaggle files, so only the doc_id is shown for them.
        title = f"&nbsp; **{html.escape(first['title'])}**" if first["title"] else ""
        st.markdown(f'<span class="cite">{doc_id}</span>{title}', unsafe_allow_html=True)
        details = [value for value in [first["source"], first["date"][:10]] if value]
        if details:
            st.caption(" · ".join(details))
        if not passages:
            st.warning("Cited, but not among the passages given to the model.")
        for passage in passages:
            st.write(passage["text"])
            st.caption(f"{passage['chunk_id']} · reranker score {passage['score']:.2f}")


def show_sources(record: dict) -> None:
    """Cards for the cited documents, then the passages the model saw but did not cite."""
    if not record["cited_doc_ids"]:
        st.caption("No document cited.")
    for doc_id in record["cited_doc_ids"]:
        show_source_card(doc_id, [passage for passage in record["passages"] if passage["doc_id"] == doc_id])
    uncited = [passage for passage in record["passages"] if passage["doc_id"] not in record["cited_doc_ids"]]
    with st.expander(f"Passages given to the model but not cited ({len(uncited)})"):
        for passage in uncited:
            st.caption(passage["chunk_id"])
            st.write(passage["text"])


def trace_graph(trace: list[dict], palette: dict) -> str:
    """Graphviz description of the path the question took: one box per step, coloured by kind."""
    lines = [f'digraph {{ rankdir=LR; bgcolor="transparent"; edge [color="{palette["edge"]}"];',
             f'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, '
             f'color="{palette["edge"]}", fontcolor="{palette["node_text"]}"];',
             'q [label="Question", shape=plaintext, style=""];']
    previous = "q"
    for number, step in enumerate(trace):
        fill = palette["node_llm"] if step["llm_call"] else palette["node_search"]
        label = f"{STEP_LABELS.get(step['step'], step['step'])}\\n{step['duration_seconds']:.1f} s"
        lines.append(f's{number} [label="{label}", fillcolor="{fill}"]; {previous} -> s{number};')
        previous = f"s{number}"
    lines.append(f'a [label="Answer", shape=plaintext, style=""]; {previous} -> a; }}')
    return "\n".join(lines)


def show_agent_decisions(record: dict) -> None:
    """What the agents decided: route, sub-questions and extra searches (multi-agent only)."""
    if "route" not in record:
        return
    tags = [f"route: {record['route']}", f"{len(record['sub_questions'])} sub-question(s)",
            f"{record['grader_loops']} extra search(es)"]
    st.markdown("".join(f'<span class="tag">{html.escape(tag)}</span>' for tag in tags), unsafe_allow_html=True)
    if record["route"] == "complex":
        for sub_question in record["sub_questions"]:
            st.markdown(f"- {sub_question}")


def show_trace(record: dict, palette: dict) -> None:
    """The path as a graph (blue: LLM call, green: search), then each step's input and output."""
    show_agent_decisions(record)
    st.graphviz_chart(trace_graph(record["trace"], palette))
    for number, step in enumerate(record["trace"], start=1):
        tokens = f" · {step['input_tokens']:,} in / {step['output_tokens']:,} out tokens" if step["llm_call"] else ""
        with st.expander(f"{number}. {STEP_LABELS.get(step['step'], step['step'])} · {step['duration_seconds']:.2f} s{tokens}"):
            input_column, output_column = st.columns(2)
            input_column.markdown("**Input**")
            input_column.json(step["input"], expanded=False)
            output_column.markdown("**Output**")
            output_column.json(step["output"], expanded=False)
