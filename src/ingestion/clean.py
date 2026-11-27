"""Clean article texts and remove empty, very short and duplicate articles."""

import re
import unicodedata


def clean_text(text: str) -> str:
    """Normalise unicode, drop control characters and collapse whitespace."""
    text = unicodedata.normalize("NFKC", text)
    printable_characters = []
    for character in text:
        is_control = unicodedata.category(character) == "Cc"
        printable_characters.append(" " if is_control else character)
    text = "".join(printable_characters)
    return re.sub(r"\s+", " ", text).strip()


def count_words(text: str) -> int:
    """Return the number of whitespace-separated words in a text."""
    return len(text.split())


def clean_articles(articles: list[dict], min_words: int) -> tuple[list[dict], dict]:
    """Clean every article and return the kept articles plus a removal report."""
    kept_articles = []
    removed = {"empty": [], "too_short": [], "duplicate": []}
    seen_texts = set()
    for article in articles:
        text = clean_text(article["text"])
        # Duplicates are detected case-insensitively; the first copy is kept.
        duplicate_key = text.lower()
        if text == "":
            removed["empty"].append(article["doc_id"])
        elif count_words(text) < min_words:
            removed["too_short"].append(article["doc_id"])
        elif duplicate_key in seen_texts:
            removed["duplicate"].append(article["doc_id"])
        else:
            seen_texts.add(duplicate_key)
            kept_articles.append({**article, "text": text})
    report = build_cleaning_report(len(articles), len(kept_articles), removed)
    return kept_articles, report


def build_cleaning_report(raw_count: int, kept_count: int, removed: dict) -> dict:
    """Summarise how many articles were removed and why."""
    return {
        "raw_articles": raw_count,
        "kept_articles": kept_count,
        "removed_empty": len(removed["empty"]),
        "removed_too_short": len(removed["too_short"]),
        "removed_duplicate": len(removed["duplicate"]),
        "removed_doc_ids": removed,
    }
