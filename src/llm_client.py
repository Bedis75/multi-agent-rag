"""The only place that calls Claude: throttle, retry with backoff, and an on-disk cache."""

import hashlib
import json
import os
import time
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from src.config import project_path

# Shared between calls so the throttle spaces out every request of the process.
THROTTLE_STATE = {"last_call_time": 0.0}
CLIENT_STATE = {"client": None}


def get_client() -> anthropic.Anthropic:
    """Create the Anthropic client once, with the key read from .env."""
    if CLIENT_STATE["client"] is None:
        load_dotenv(project_path(".env"))
        # max_retries=0: retries are done by call_claude so they are visible and configurable.
        CLIENT_STATE["client"] = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], max_retries=0)
    return CLIENT_STATE["client"]


def make_cache_key(request: dict) -> str:
    """Hash the full request so identical requests share one cache file."""
    serialized = json.dumps(request, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def cache_file(cache_key: str, config: dict) -> Path:
    """Return the cache file of one request."""
    return project_path(config["paths"]["cache_dir"]) / "llm" / f"{cache_key}.json"


def wait_for_throttle(requests_per_minute: int) -> None:
    """Sleep just long enough to stay under the requests-per-minute limit."""
    minimum_gap = 60.0 / requests_per_minute
    elapsed = time.monotonic() - THROTTLE_STATE["last_call_time"]
    if elapsed < minimum_gap:
        time.sleep(minimum_gap - elapsed)
    THROTTLE_STATE["last_call_time"] = time.monotonic()


def backoff_seconds(attempt: int, error: anthropic.APIError, llm_settings: dict) -> float:
    """Exponential backoff delay, or the server's retry-after value when it sends one."""
    response = getattr(error, "response", None)
    if response is not None and response.headers.get("retry-after"):
        return float(response.headers["retry-after"])
    delay = llm_settings["backoff_base_seconds"] * (2 ** attempt)
    return min(delay, llm_settings["backoff_max_seconds"])


def is_retryable(error: anthropic.APIError) -> bool:
    """Rate limits, server errors and network errors are worth retrying; 4xx errors are not."""
    if isinstance(error, (anthropic.RateLimitError, anthropic.APIConnectionError)):
        return True
    return isinstance(error, anthropic.APIStatusError) and error.status_code >= 500


def send_with_retries(request: dict, llm_settings: dict) -> anthropic.types.Message:
    """Send one request, retrying with backoff on retryable errors."""
    for attempt in range(llm_settings["max_attempts"]):
        wait_for_throttle(llm_settings["requests_per_minute"])
        try:
            return get_client().messages.create(**request)
        except anthropic.APIError as error:
            if not is_retryable(error) or attempt == llm_settings["max_attempts"] - 1:
                raise
            delay = backoff_seconds(attempt, error, llm_settings)
            print(f"  Claude API error ({type(error).__name__}), retry in {delay:.0f}s")
            time.sleep(delay)
    raise RuntimeError("unreachable")


def build_request(system_prompt: str, user_message: str, effort: str, llm_settings: dict) -> dict:
    """Build the Messages API request. No temperature/top_p/top_k: this model rejects them."""
    return {
        "model": llm_settings["model"],
        "max_tokens": llm_settings["max_tokens"],
        "system": system_prompt,
        "messages": [{"role": "user", "content": user_message}],
        "output_config": {"effort": effort},
    }


def call_claude(system_prompt: str, user_message: str, effort: str, config: dict) -> dict:
    """Return Claude's text answer with token counts and duration, from cache when possible."""
    request = build_request(system_prompt, user_message, effort, config["llm"])
    path = cache_file(make_cache_key(request), config)
    if path.exists():
        # The cached duration is the original API time, so latency stays comparable across reruns.
        with open(path, encoding="utf-8") as cached:
            return {**json.load(cached), "from_cache": True}
    start = time.monotonic()
    message = send_with_retries(request, config["llm"])
    text_parts = [block.text for block in message.content if block.type == "text"]
    result = {
        "text": "".join(text_parts),
        "stop_reason": message.stop_reason,
        "input_tokens": message.usage.input_tokens,
        "output_tokens": message.usage.output_tokens,
        "duration_seconds": round(time.monotonic() - start, 3),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as output_file:
        json.dump(result, output_file, ensure_ascii=False, indent=2)
    return {**result, "from_cache": False}
