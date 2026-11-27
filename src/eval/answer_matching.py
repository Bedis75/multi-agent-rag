"""Compare a predicted short answer with the ground-truth answer by normalised matching."""

import re
import string

YES_WORDS = {"yes", "true"}
NO_WORDS = {"no", "false"}
ABSTENTION_TEXT = "insufficient information"


def normalize_answer(text: str) -> str:
    """Lowercase, drop punctuation and the articles a/an/the, collapse spaces."""
    text = text.lower()
    text = "".join(" " if character in string.punctuation else character for character in text)
    words = [word for word in text.split() if word not in {"a", "an", "the"}]
    return " ".join(words)


def is_abstention(answer: str) -> bool:
    """True if the answer says the information is missing."""
    return ABSTENTION_TEXT in normalize_answer(answer)


def yes_no_value(answer: str) -> str | None:
    """Return 'yes' or 'no' if the normalised answer is one of those words, otherwise None."""
    normalized = normalize_answer(answer)
    if normalized in YES_WORDS:
        return "yes"
    if normalized in NO_WORDS:
        return "no"
    return None


def contains_phrase(text: str, phrase: str) -> bool:
    """True if the phrase appears in the text as whole words."""
    return re.search(rf"(^| ){re.escape(phrase)}( |$)", text) is not None


def match_answer(predicted: str, gold: str) -> bool | None:
    """Return True or False when normalised matching can decide, or None when a judge is needed."""
    gold_normalized = normalize_answer(gold)
    predicted_normalized = normalize_answer(predicted)
    if is_abstention(gold) or is_abstention(predicted):
        return is_abstention(gold) and is_abstention(predicted)
    if predicted_normalized == gold_normalized:
        return True
    gold_yes_no, predicted_yes_no = yes_no_value(gold), yes_no_value(predicted)
    if gold_yes_no is not None and predicted_yes_no is not None:
        return gold_yes_no == predicted_yes_no
    if gold_normalized and contains_phrase(predicted_normalized, gold_normalized):
        return True
    return None
