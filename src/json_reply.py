"""Read the JSON object in a Claude reply."""

import json


def parse_json_reply(text: str) -> dict | None:
    """Return the JSON object between the first '{' and the last '}', or None if there is none."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
