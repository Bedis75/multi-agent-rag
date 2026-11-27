"""The LangGraph multi-agent pipeline and its three ablations.

router --simple--> B2 path (hybrid + rerank, one answer call) --> end
       --complex-> query agent --> retrieval agent --> grader --enough--> answer agent --> end
                                        ^                 |
                                        +--new query------+   (at most agents.max_grader_loops times)
"""

import time
from functools import partial

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.agents.answer_agent import write_answer
from src.agents.grader_agent import grade_evidence
from src.agents.query_agent import split_question
from src.agents.retrieval_agent import retrieve_for_queries
from src.agents.router_agent import classify_question
from src.agents.state import AgentState, initial_state
from src.baselines.rag_answer import write_rag_answer
from src.record import build_record
from src.retrieval.retriever import retrieve_hybrid_reranked
from src.trace import make_step


def answer_with_b2_path(state: AgentState, resources: dict, settings: dict) -> dict:
    """Simple questions: exactly the B2 pipeline (hybrid + rerank, then one answer call)."""
    start = time.monotonic()
    passages = retrieve_hybrid_reranked(resources, state["question"], settings)
    step_output = {"chunk_ids": [passage["chunk_id"] for passage in passages]}
    retrieve_step = make_step("retrieve_hybrid_reranked", {"query": state["question"]}, step_output, time.monotonic() - start)
    parsed, raw_text, answer_step = write_rag_answer(state["question"], passages, settings)
    return {
        "passages": passages,
        "retained_passages": passages,
        "short_answer": parsed["short_answer"],
        "explanation": parsed["explanation"],
        "cited_doc_ids": parsed["cited_doc_ids"],
        "raw_answer": raw_text,
        "trace": state["trace"] + [retrieve_step, answer_step],
    }


def read_route(state: AgentState) -> str:
    """Tell LangGraph which branch the router chose."""
    return state["route"]


def read_next_step(state: AgentState) -> str:
    """Tell LangGraph whether the grader asked for another search or for the answer."""
    return state["next_step"]


def build_agent_graph(resources: dict, config: dict, use_router: bool, use_query_agent: bool, use_grader: bool) -> CompiledStateGraph:
    """Assemble the graph; each flag set to False removes one agent (the ablations)."""
    # Node functions take `settings`, because LangGraph reserves the parameter name `config` for its own use.
    graph = StateGraph(AgentState)
    graph.add_node("retrieve", partial(retrieve_for_queries, resources=resources, settings=config))
    graph.add_node("answer", partial(write_answer, settings=config))
    first_complex_step = "query" if use_query_agent else "retrieve"
    if use_router:
        graph.add_node("router", partial(classify_question, settings=config))
        graph.add_node("b2_path", partial(answer_with_b2_path, resources=resources, settings=config))
        graph.add_edge(START, "router")
        graph.add_conditional_edges("router", read_route, {"simple": "b2_path", "complex": first_complex_step})
        graph.add_edge("b2_path", END)
    else:
        graph.add_edge(START, first_complex_step)
    if use_query_agent:
        graph.add_node("query", partial(split_question, settings=config))
        graph.add_edge("query", "retrieve")
    if use_grader:
        graph.add_node("grader", partial(grade_evidence, settings=config))
        graph.add_edge("retrieve", "grader")
        graph.add_conditional_edges("grader", read_next_step, {"retrieve": "retrieve", "answer": "answer"})
    else:
        graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", END)
    return graph.compile()


def run_agent_graph(system_name: str, question: str, resources: dict, config: dict, flags: dict) -> dict:
    """Run the graph on one question and turn its final state into the common output record."""
    graph = build_agent_graph(resources, config, flags["use_router"], flags["use_query_agent"], flags["use_grader"])
    final_state = graph.invoke(initial_state(question))
    parsed = {
        "short_answer": final_state["short_answer"],
        "explanation": final_state["explanation"],
        "cited_doc_ids": final_state["cited_doc_ids"],
    }
    record = build_record(system_name, question, final_state["retained_passages"], parsed, final_state["raw_answer"], final_state["trace"])
    # Retrieval metrics use every passage the agents found, not only those the grader kept.
    record["candidate_doc_ids"] = unique_doc_ids(final_state["passages"])
    record["route"] = final_state["route"]
    record["sub_questions"] = final_state["sub_questions"]
    record["grader_loops"] = final_state["loops_done"]
    return record


def unique_doc_ids(passages: list[dict]) -> list[str]:
    """Return the doc_ids of the passages in order, without repeats."""
    doc_ids = []
    for passage in passages:
        if passage["doc_id"] not in doc_ids:
            doc_ids.append(passage["doc_id"])
    return doc_ids


ALL_AGENTS = {"use_router": True, "use_query_agent": True, "use_grader": True}


def answer_multi_agent(question: str, resources: dict, config: dict) -> dict:
    """The full multi-agent system."""
    return run_agent_graph("multi_agent", question, resources, config, ALL_AGENTS)


def answer_without_router(question: str, resources: dict, config: dict) -> dict:
    """Ablation: every question takes the complex path."""
    return run_agent_graph("ma_no_router", question, resources, config, {**ALL_AGENTS, "use_router": False})


def answer_without_query_agent(question: str, resources: dict, config: dict) -> dict:
    """Ablation: complex questions are searched as one query, without sub-questions."""
    return run_agent_graph("ma_no_query", question, resources, config, {**ALL_AGENTS, "use_query_agent": False})


def answer_without_grader(question: str, resources: dict, config: dict) -> dict:
    """Ablation: all retrieved passages go straight to the answer agent, no grading or second search."""
    return run_agent_graph("ma_no_grader", question, resources, config, {**ALL_AGENTS, "use_grader": False})
