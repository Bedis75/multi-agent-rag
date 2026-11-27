"""Help the human review of the BBC draft questions.

python -m src.eval.review_bbc_drafts sheet     writes eval/bbc_review_sheet.md (each draft with its evidence)
python -m src.eval.review_bbc_drafts finalize  copies drafts marked "validated" into eval/questions_bbc.jsonl
"""

import sys

from src.config import load_config, project_path
from src.jsonl_files import read_jsonl, write_jsonl
from src.retrieval.bm25_index import bm25_index_path, load_bm25_index, search_bm25

EXCERPT_WORDS = 120


def excerpt(text: str) -> str:
    """Return the first words of a text."""
    return " ".join(text.split()[:EXCERPT_WORDS]) + " ..."


def describe_draft(draft: dict, articles_by_id: dict, bm25_index: dict) -> list[str]:
    """Write the markdown lines of one draft: question, answer and the texts to check it against."""
    lines = [f"## {draft['question_id']} ({draft['question_type']})", "", f"**Q:** {draft['question']}", "",
             f"**A:** {draft['answer']}", ""]
    for note_name, note in draft["generator_notes"].items():
        lines += [f"*{note_name}:* {note}", ""]
    for doc_id in draft["evidence_doc_ids"]:
        lines += [f"Evidence `{doc_id}`: {excerpt(articles_by_id[doc_id]['text'])}", ""]
    if draft["question_type"] == "null":
        # Unanswerable questions must not be answered by ANY article: show the closest BBC passages.
        lines += ["Closest BBC passages (BM25), check none answers the question:", ""]
        for hit in search_bm25(bm25_index, draft["question"], k=3):
            lines += [f"- `{hit['chunk_id']}`: {excerpt(hit['text'])}"]
        lines.append("")
    return lines


def write_review_sheet(config: dict) -> None:
    """Write eval/bbc_review_sheet.md with every draft and its evidence."""
    eval_dir = project_path(config["paths"]["eval_dir"])
    drafts = read_jsonl(eval_dir / "questions_bbc_draft.jsonl")
    articles = read_jsonl(project_path(config["paths"]["processed_dir"]) / "bbc_articles.jsonl")
    articles_by_id = {article["doc_id"]: article for article in articles}
    bm25_index = load_bm25_index(bm25_index_path(project_path(config["paths"]["index_dir"]), "bbc"))
    lines = ["# BBC draft questions: review sheet", ""]
    for draft in drafts:
        lines += describe_draft(draft, articles_by_id, bm25_index)
    (eval_dir / "bbc_review_sheet.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote eval/bbc_review_sheet.md ({len(drafts)} drafts)")


def finalize_validated(config: dict) -> None:
    """Copy only the drafts whose review_status is 'validated' into eval/questions_bbc.jsonl."""
    eval_dir = project_path(config["paths"]["eval_dir"])
    drafts = read_jsonl(eval_dir / "questions_bbc_draft.jsonl")
    validated = [draft for draft in drafts if draft["review_status"] == "validated"]
    write_jsonl(validated, eval_dir / "questions_bbc.jsonl")
    print(f"Saved {len(validated)} validated questions (of {len(drafts)}) to eval/questions_bbc.jsonl")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "sheet"
    if command == "finalize":
        finalize_validated(load_config())
    else:
        write_review_sheet(load_config())
