"""Thin client for the local Ollama server (stdlib only - no requests/httpx).

Every call is timed and token-counted so the evaluation can report cost and
latency alongside accuracy, and so a run can be reproduced from the log.
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request

HOST = "http://127.0.0.1:11434"

# A hosted model is reached through the same `generate` entry point: any model
# name in CLOUD_MODELS is sent to an OpenAI-compatible endpoint instead of
# Ollama. Keeping one entry point means the pipeline, the rules and the
# evaluation do not know which side of the wire the model lives on.
CLOUD_MODELS = {"deepseek-flash", "deepseek-v4-pro"}
CLOUD_BASE = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1")
CLOUD_KEY = os.environ.get("LLM_API_KEY", "")
KEEP_ALIVE = "20m"
MAX_RETRIES = 3


def unload(model: str) -> None:
    """Free the model's memory. Two 17 GB models resident at once is what
    crashed the server during the first loop experiment."""
    body = json.dumps({"model": model, "keep_alive": 0}).encode()
    req = urllib.request.Request(f"{HOST}/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=60).read()
    except Exception:
        pass


def _revive_server() -> None:
    """The desktop app owns the model directory, so relaunching it is the only
    recovery path available from inside the sandbox."""
    try:
        subprocess.run(["open", "-a", "Ollama"], check=False, timeout=20)
    except Exception:
        pass
    time.sleep(10)


class LLMError(RuntimeError):
    pass


def available_models() -> list[str]:
    try:
        with urllib.request.urlopen(f"{HOST}/api/tags", timeout=5) as r:
            data = json.load(r)
        return [m["name"] for m in data.get("models", [])]
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LLMError(f"Ollama is not reachable at {HOST}: {exc}") from exc


def generate(model: str, prompt: str, *, schema: dict | None = None,
             temperature: float = 0.7, num_predict: int = 1600,
             timeout: int = 900, seed: int | None = None,
             think: bool = False) -> dict:
    """Run one completion. Returns {text, seconds, tokens_in, tokens_out, model}."""
    if model in CLOUD_MODELS:
        return _generate_cloud(model, prompt, schema=schema, temperature=temperature,
                               num_predict=num_predict, timeout=timeout)
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": KEEP_ALIVE,
        # both installed models are reasoning models; left on, they spend the whole
        # budget in the thinking channel and return an empty answer.
        "think": think,
        # the context has to hold the prompt AND the whole answer; a fixed 4096
        # silently truncates any three-week block (seen at 6290 output tokens)
        "options": {"temperature": temperature, "num_predict": num_predict,
                    "num_ctx": max(4096, min(16384, num_predict + 3072)),
                    "top_p": 0.9},
    }
    if seed is not None:
        payload["options"]["seed"] = seed
    if schema is not None:
        payload["format"] = schema
    else:
        payload["format"] = "json"

    body = json.dumps(payload).encode()
    started = time.time()
    data = None
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        req = urllib.request.Request(f"{HOST}/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        # a socket timeout does not fire while the server trickles keep-alives, so
        # run the call in a thread and abandon it when the budget is gone; one hung
        # generation previously burned 2.7 hours of a batch
        box: dict = {}

        def _call():
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    box["data"] = json.load(resp)
            except Exception as exc:              # noqa: BLE001 - reported below
                box["error"] = exc

        worker = threading.Thread(target=_call, daemon=True)
        worker.start()
        worker.join(timeout)
        if worker.is_alive():
            raise LLMError(f"{model} exceeded its {timeout}s time budget")
        if "data" not in box:
            exc = box.get("error")
            if isinstance(exc, urllib.error.HTTPError):
                detail = exc.read().decode("utf-8", "replace")[:400]
                last_error = f"HTTP {exc.code}: {detail}"
            else:
                last_error = f"connection error: {exc}"
            if attempt < MAX_RETRIES:
                time.sleep(3 * attempt)
                try:
                    urllib.request.urlopen(f"{HOST}/api/tags", timeout=5).read()
                except Exception:
                    _revive_server()
            continue
        data = box["data"]
        break
    if data is None:
        raise LLMError(f"Ollama call failed after {MAX_RETRIES} attempts ({last_error})")
    seconds = time.time() - started
    text = data.get("response", "")
    if not text.strip():
        raise LLMError(
            f"{model} returned no answer (done_reason={data.get('done_reason')}, "
            f"thinking_tokens={len(data.get('thinking') or '')}). "
            f"Raise num_predict or keep think=False."
        )
    return {
        "text": text,
        "seconds": round(seconds, 2),
        "tokens_in": data.get("prompt_eval_count", 0),
        "tokens_out": data.get("eval_count", 0),
        "done_reason": data.get("done_reason", ""),
        "model": model,
    }


def _generate_cloud(model: str, prompt: str, *, schema: dict | None,
                    temperature: float, num_predict: int, timeout: int) -> dict:
    """One call to an OpenAI-compatible endpoint.

    Ollama enforces the schema as a grammar; hosted APIs only guarantee valid
    JSON, so the schema travels in the prompt and the caller still validates.
    """
    if not CLOUD_KEY:
        raise LLMError("LLM_API_KEY is not set; cannot call a hosted model")

    instruction = ("Return only a JSON object. No prose, no markdown fences.")
    body_text = prompt
    if schema is not None:
        body_text += ("\n\nReturn JSON that validates against this schema:\n"
                      + json.dumps(schema, indent=None))
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": instruction},
                     {"role": "user", "content": body_text}],
        "temperature": temperature,
        "max_tokens": num_predict,
        "response_format": {"type": "json_object"},
        # hosted models reason by default; the reasoning eats the token budget and
        # leaves `content` empty, exactly like think=True on the local ones
        "thinking": {"type": "disabled"},
    }
    request = urllib.request.Request(
        f"{CLOUD_BASE}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {CLOUD_KEY}"})

    started = time.time()
    last_error = ""
    for attempt in range(1, MAX_RETRIES + 1):
        box: dict = {}

        def _call():
            try:
                with urllib.request.urlopen(request, timeout=timeout) as resp:
                    box["data"] = json.load(resp)
            except Exception as exc:                 # noqa: BLE001
                box["error"] = exc

        worker = threading.Thread(target=_call, daemon=True)
        worker.start()
        worker.join(timeout)
        if worker.is_alive():
            raise LLMError(f"{model} exceeded its {timeout}s time budget")
        if "data" not in box:
            exc = box.get("error")
            if isinstance(exc, urllib.error.HTTPError):
                detail = exc.read().decode("utf-8", "replace")[:300]
                last_error = f"HTTP {exc.code}: {detail}"
            else:
                last_error = f"connection error: {exc}"
            if attempt < MAX_RETRIES:
                time.sleep(2 * attempt)
            continue
        data = box["data"]
        break
    else:
        raise LLMError(f"{model} call failed after {MAX_RETRIES} attempts ({last_error})")

    choice = (data.get("choices") or [{}])[0]
    text = (choice.get("message") or {}).get("content") or ""
    usage = data.get("usage") or {}
    return {
        "text": text,
        "seconds": time.time() - started,
        "tokens_in": usage.get("prompt_tokens", 0),
        "tokens_out": usage.get("completion_tokens", 0),
        "model": model,
    }


def plan_schema(weeks: int = 3) -> dict:
    """The JSON schema Ollama is constrained to, with the week count pinned.

    minItems/maxItems is the only reliable way to stop a model from answering
    with a single week, so the block length has to live in the schema.
    """
    schema = copy.deepcopy(_SCHEMA_TEMPLATE)
    schema["properties"]["weeks"]["minItems"] = weeks
    schema["properties"]["weeks"]["maxItems"] = weeks
    return schema


PLAN_SCHEMA = None   # set at the bottom of this module, after the template

_SCHEMA_TEMPLATE = {
    "type": "object",
    "properties": {
        "weeks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "week": {"type": "integer"},
                    "days": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "day": {"type": "string",
                                        "enum": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]},
                                "warmup_minutes": {"type": "integer"},
                                "cooldown_minutes": {"type": "integer"},
                                "exercises": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "name": {"type": "string"},
                                            "sets": {"type": "integer"},
                                            "reps": {"type": "integer"},
                                            "minutes": {"type": "integer"},
                                            "rpe": {"type": "integer"},
                                            "rest_seconds": {"type": "integer"},
                                            "intensity": {"type": "string",
                                                          "enum": ["moderate", "vigorous"]},
                                        },
                                        "required": ["name"],
                                    },
                                },
                            },
                            "required": ["day", "exercises"],
                        },
                    },
                },
                "required": ["week", "days"],
            },
        },
        "notes": {"type": "string"},
    },
    "required": ["weeks"],
}

PLAN_SCHEMA = plan_schema(3)
