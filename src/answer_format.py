"""Show passages to Claude and read its 'ANSWER: ... EXPLANATION: ...' reply."""

import re

INSUFFICIENT_ANSWER = "Insufficient information"
DOC_ID_PATTERN = re.compile(r"^(mh|bbc)-\d+$")
METADATA_LABELS = [("source", "Source"), ("date", "Date"), ("title", "Title")]


def format_passage(passage: dict) -> str:
    """Write one passage as '[doc_id] Source: ... | Date: ... | Title: ...' followed by its text."""
    labels = []
    for field, label in METADATA_LABELS:
        if passage[field]:
            labels.append(f"{label}: {passage[field]}")
    header = f"[{passage['doc_id']}] " + " | ".join(labels)
    return header.strip() + "\n" + passage["text"]


def format_passages(passages: list[dict]) -> str:
    """Write all passages separated by blank lines."""
    return "\n\n".join(format_passage(passage) for passage in passages)


def extract_cited_doc_ids(text: str) -> list[str]:
    """Return the doc_ids cited in square brackets, in order, without repeats."""
    cited = []
    for bracket_content in re.findall(r"\[([^\]]+)\]", text):
        for candidate in re.split(r"[,;\s]+", bracket_content):
            if DOC_ID_PATTERN.match(candidate) and candidate not in cited:
                cited.append(candidate)
    return cited


def parse_answer(text: str) -> dict:
    """Split Claude's reply into the short answer, the explanation and the cited doc_ids."""
    answer_match = re.search(r"ANSWER:\s*(.+)", text)
    explanation_match = re.search(r"EXPLANATION:\s*(.+)", text, flags=re.DOTALL)
    short_answer = answer_match.group(1).strip() if answer_match else text.strip().split("\n")[0]
    explanation = explanation_match.group(1).strip() if explanation_match else ""
    return {
        "short_answer": short_answer,
        "explanation": explanation,
        "cited_doc_ids": extract_cited_doc_ids(explanation),
    }
