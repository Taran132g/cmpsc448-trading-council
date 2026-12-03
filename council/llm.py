"""LLM backend: Claude Haiku 4.5 through the `claude -p` CLI, with an on-disk cache.

Every call is cached by (model, system, prompt, sample) so experiments are resumable
and ablations reuse the exact same agent outputs.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
from pathlib import Path

from .data import ROOT

MODEL = "claude-haiku-4-5-20251001"
CACHE_DIR = ROOT / "cache" / "llm"
TIMEOUT_S = 120
MAX_TRIES = 3


class LLMError(RuntimeError):
    pass


def _key(model: str, system: str, prompt: str, sample: int) -> str:
    return hashlib.sha256(json.dumps([model, system, prompt, sample]).encode()).hexdigest()[:24]


def parse_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply (handles ```json fences and chatter)."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON object in reply: {text[:120]!r}")
    return json.loads(m.group(0))


def _run_cli(model: str, system: str, prompt: str) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "CLAUDECODE")}
    env["MAX_THINKING_TOKENS"] = "0"  # the CLI enables extended thinking by default; agents answer directly
    cmd = ["claude", "-p", "--model", model, "--system-prompt", system, "--tools", "",
           "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence",
           "--output-format", "json"]
    # Own process group so a timeout kills the whole claude tree, not just the direct child.
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, env=env, start_new_session=True, cwd="/tmp")
    try:
        out, err = proc.communicate(prompt, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        raise LLMError("timeout")
    if proc.returncode != 0:
        raise LLMError(f"claude exited {proc.returncode}: {(err or out)[:300]}")
    meta = json.loads(out)
    if meta.get("is_error"):
        raise LLMError(f"claude error: {str(meta.get('result'))[:300]}")
    usage = meta.get("usage", {})
    return {"text": meta.get("result", ""), "in_tokens": usage.get("input_tokens", 0),
            "out_tokens": usage.get("output_tokens", 0), "cost_usd": meta.get("total_cost_usd", 0.0),
            "latency_ms": meta.get("duration_api_ms", 0)}


def call(system: str, prompt: str, sample: int = 0, model: str = MODEL) -> dict:
    """Return {"json": parsed reply, "text", token counts, "cached"}. Raises LLMError after retries."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{_key(model, system, prompt, sample)}.json"
    if path.exists():
        return {**json.loads(path.read_text()), "cached": True}
    last = None
    for attempt in range(MAX_TRIES):
        try:
            # A retry after a bad reply nudges the prompt so the CLI doesn't get the same input.
            res = _run_cli(model, system, prompt + ("\n\nReturn ONLY the JSON object." if attempt else ""))
            res["json"] = parse_json(res["text"])
            path.write_text(json.dumps(res))
            return {**res, "cached": False}
        except (LLMError, ValueError, json.JSONDecodeError) as e:
            last = e
            if "limit" in str(e).lower():
                break
    raise LLMError(f"failed after retries: {last}")
