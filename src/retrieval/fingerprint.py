"""Compute a fingerprint of the chunks so an index is rebuilt only when they change."""

import hashlib


def fingerprint_chunks(chunks: list[dict], extra_setting: str = "") -> str:
    """Hash every chunk id and text, plus one extra setting such as the model name."""
    digest = hashlib.sha256(extra_setting.encode("utf-8"))
    for chunk in chunks:
        digest.update(chunk["chunk_id"].encode("utf-8"))
        digest.update(chunk["text"].encode("utf-8"))
    return digest.hexdigest()
