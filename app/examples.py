"""Texts shown in the app: example questions (checked against the articles), collection notes, methods."""

EXAMPLE_QUESTIONS = {
    "bbc": [
        "Who did England beat in the final of the Dubai Sevens?",  # Fiji
        "How much does Sun Grid cost per hour?",  # $1
        "What is the price of the Gizmondo?",  # £229
        "Which rapper did 50 Cent throw out of G-Unit?",  # The Game
        "How many schools signed up for the 2005 mock election?",  # about 600
        "What was the production budget of the film Ray?",  # not in the corpus
    ],
    "multihop": [
        "Who is the individual that persuaded Adam Yedidia to change careers, was once compared to Warren "
        "Buffet but not by TechCrunch, and is alleged by the prosecution to have committed fraud for personal gain?",
        "Did the Fortune article imply that Alameda Research's business practices with FTX were illegal, in "
        "contrast to the TechCrunch article's focus on the valuation of Alameda Research's assets in FTT tokens?",
        "Between the TechCrunch report on the Google antitrust case published on October 31, 2023, and the "
        "TechCrunch report on the class action antitrust suit against Google published on December 15, 2023, "
        "was there consistency in the portrayal of Google's alleged anticompetitive behavior?",
    ],
}

SHORT_LABELS = {
    "multihop": ["Who persuaded Adam Yedidia…? (inference)", "Fortune vs TechCrunch on Alameda (comparison)",
                 "Google antitrust, Oct vs Dec (temporal)"],
}

COLLECTION_NOTES = {"bbc": "BBC News articles, 2004–2005", "multihop": "MultiHop-RAG benchmark, news from late 2023"}

# Captions of the system choices, in the order: Multi-agent, B2, Compare.
SYSTEM_NOTES = ["Agents for complex questions", "Single-pass RAG, one LLM call", "B2 and multi-agent side by side"]

METHODS = {
    "Multi-agent": "A router sends simple questions to the B2 pipeline. Complex questions are split into "
                   "sub-questions by the query agent; the retrieval agent runs the B2 search for each one; the "
                   "grader keeps the useful passages and may run one more search; the answer agent writes the answer.",
    "B2": "BM25 and dense search, merged with Reciprocal Rank Fusion, reranked by a cross-encoder; the top 8 "
          "passages go to a single answer call that cites a [doc_id] for each claim.",
}


def example_label(collection: str, index: int) -> str:
    """Return the short button label of an example question."""
    if collection in SHORT_LABELS:
        return SHORT_LABELS[collection][index]
    return EXAMPLE_QUESTIONS[collection][index]
