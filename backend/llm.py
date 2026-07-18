"""LLM client for AI-assisted causal summaries.

Provider is auto-detected from environment variables (first match wins):
  GROQ_API_KEY       -> Groq            (model: LLM_MODEL or qwen/qwen3.6-27b)
  GEMINI_API_KEY     -> Google Gemini   (model: LLM_MODEL or gemini-2.0-flash)
  OPENAI_API_KEY     -> OpenAI          (model: LLM_MODEL or gpt-4o-mini)
  ANTHROPIC_API_KEY  -> Anthropic       (model: LLM_MODEL or claude-3-5-haiku-latest)

Every call returns None on any failure so the caller can fall back to the
rule-based summary. The scoring pipeline (run.sh) never imports this module,
keeping the submission contract network-free.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request

TIMEOUT_SECONDS = 45

SYSTEM_PROMPT = (
    "You are the causal-inference layer of a revenue forecasting utility used by "
    "digital marketing agencies. You receive a JSON context with historical "
    "performance, probabilistic forecasts, and detected anomalies for an "
    "e-commerce advertiser running Google Ads, Microsoft Ads, and Meta Ads. "
    "Write a plain-text analysis grounded ONLY in the numbers provided - never "
    "invent data. Cover, in order: (1) the causal drivers behind the current "
    "forecast level, (2) interpretation of the detected anomalies, (3) the main "
    "operational risks for the planning window, (4) one concrete budget "
    "recommendation. Note attribution caveats where relevant (Meta revenue is "
    "derived from conversion counts, not measured dollars). Keep it concise - "
    "roughly one short paragraph per topic, around 200 words total. Plain text "
    "only: no markdown, no bullet symbols, no word counting. Professional and "
    "direct."
)


def detect_provider() -> str | None:
    for env, provider in (
        ("GROQ_API_KEY", "groq"),
        ("GEMINI_API_KEY", "gemini"),
        ("OPENAI_API_KEY", "openai"),
        ("ANTHROPIC_API_KEY", "anthropic"),
    ):
        if os.getenv(env):
            return provider
    return None


def _post_json(url: str, payload: dict, headers: dict) -> dict | None:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, method="POST")
    request.add_header("Content-Type", "application/json")
    # Some API edges (e.g. Groq's) reject urllib's default User-Agent
    request.add_header("User-Agent", "kestrel-forecast/1.0")
    for key, value in headers.items():
        request.add_header(key, value)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return json.loads(response.read().decode("utf-8"))
    except Exception:
        return None


def _strip_reasoning(text: str) -> str:
    """Reasoning models (e.g. Qwen on Groq) emit <think>...</think> blocks
    before the answer; keep only the final answer."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>")[0]
    return cleaned.strip()


def _call_gemini(context: str) -> str | None:
    model = os.getenv("LLM_MODEL", "gemini-2.0-flash")
    key = os.getenv("GEMINI_API_KEY")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"parts": [{"text": context}]}],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 600},
    }
    data = _post_json(url, payload, {})
    try:
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (KeyError, IndexError, TypeError):
        return None


def _call_groq(context: str) -> str | None:
    """Groq exposes an OpenAI-compatible chat completions API. Qwen models
    on Groq are reasoning models: try to disable thinking first, and fall
    back to a large token budget plus <think> stripping if the parameter is
    not supported for the chosen model."""
    model = os.getenv("LLM_MODEL", "qwen/qwen3.6-27b")
    headers = {"Authorization": f"Bearer {os.getenv('GROQ_API_KEY')}"}
    base_payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": context},
        ],
        "temperature": 0.3,
    }
    url = "https://api.groq.com/openai/v1/chat/completions"
    data = _post_json(url, {**base_payload, "max_tokens": 1024, "reasoning_effort": "none"}, headers)
    if data is None:
        data = _post_json(url, {**base_payload, "max_tokens": 8192}, headers)
    try:
        return data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError):
        return None


def _call_openai(context: str) -> str | None:
    model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": context},
        ],
        "temperature": 0.3,
        "max_tokens": 600,
    }
    data = _post_json(
        "https://api.openai.com/v1/chat/completions",
        payload,
        {"Authorization": f"Bearer {os.getenv('OPENAI_API_KEY')}"},
    )
    try:
        return data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError):
        return None


def _call_anthropic(context: str) -> str | None:
    model = os.getenv("LLM_MODEL", "claude-3-5-haiku-latest")
    payload = {
        "model": model,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": context}],
        "max_tokens": 600,
        "temperature": 0.3,
    }
    data = _post_json(
        "https://api.anthropic.com/v1/messages",
        payload,
        {"x-api-key": os.getenv("ANTHROPIC_API_KEY", ""), "anthropic-version": "2023-06-01"},
    )
    try:
        return data["content"][0]["text"].strip()
    except (KeyError, IndexError, TypeError):
        return None


def generate_causal_summary(context: dict) -> tuple[str | None, str | None]:
    """Returns (narrative, provider). (None, None) when no key or call failed."""
    provider = detect_provider()
    if provider is None:
        return None, None
    context_text = "Context JSON:\n" + json.dumps(context, indent=2, default=str)
    caller = {
        "groq": _call_groq,
        "gemini": _call_gemini,
        "openai": _call_openai,
        "anthropic": _call_anthropic,
    }[provider]
    raw = caller(context_text)
    if raw is None:
        return None, provider
    narrative = _strip_reasoning(raw)
    return (narrative or None), provider
