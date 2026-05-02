"""
Analyze user queries using ASI:One to determine the best HuggingFace
pipeline task and search keywords. Falls back to lightweight heuristics
when ASI_ONE_API_KEY is not configured or the API call fails.
"""

from __future__ import annotations

import json
from typing import Any, Dict

import httpx

from config import ASI_ONE_API_KEY, ASI_ONE_API_URL, TASK_MAP

# Local default so we don't rely on config having it
DEFAULT_TASK = "text-generation"
ASI_ONE_MODEL = "asi1-mini"  # Use an ASI:One family model as required

ANALYZER_PROMPT = """You are an expert HuggingFace model selector. Given ANY user query, determine:
1. The best HuggingFace pipeline task
2. Concise search keywords to find the right model
3. The exact inference input

Valid pipeline tasks: {tasks}

Respond ONLY with valid JSON (no markdown, no extra text):
{{
  "task": "<pipeline_tag>",
  "search_query": "<keywords to search models on HuggingFace>",
  "inference_input": "<the input to send to the model>",
  "needs_inference": true
}}

Set needs_inference to false ONLY if the user is asking about models (not running one).
"""


def _fallback_analyze(user_text: str) -> Dict[str, Any]:
    t = user_text.lower()
    # Simple keyword heuristics across modalities
    if any(k in t for k in ["summarize:", "tl;dr", "summarise:"]):
        task = "summarization"
        search = "summarization"
        inf = user_text.replace("summarize:", "").strip()
    elif "translate" in t:
        task = "translation"
        search = "translation"
        inf = user_text.replace("translate", "").strip() or user_text
    elif any(k in t for k in ["tts", "text to speech", "read aloud"]):
        task = "text-to-speech"
        search = "text to speech"
        inf = user_text
    elif any(k in t for k in ["generate an image", "text-to-image", "draw ", "create a picture", "make an image"]):
        task = "text-to-image"
        search = "text to image"
        inf = user_text
    elif any(k in t for k in ["zero-shot", "classify:"]):
        task = "zero-shot-classification"
        search = "zero shot classification"
        inf = user_text
    elif "which model" in t or "list models" in t or "best model" in t:
        task = DEFAULT_TASK
        search = user_text
        inf = user_text
        return {
            "task": task,
            "search_query": search,
            "inference_input": inf,
            "needs_inference": False,
        }
    else:
        task = DEFAULT_TASK
        search = "text generation instruct"
        inf = user_text

    return {
        "task": task,
        "search_query": search,
        "inference_input": inf,
        "needs_inference": True,
    }


async def _call_asi_one(user_text: str) -> Dict[str, Any]:
    """Call ASI:One's OpenAI-compatible chat completions to get a JSON plan."""
    prompt = ANALYZER_PROMPT.format(tasks=sorted(TASK_MAP.keys()))
    headers = {
        "Authorization": f"Bearer {ASI_ONE_API_KEY}",
        "Content-Type": "application/json",
    }
    body = {
        "model": ASI_ONE_MODEL,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_text},
        ],
        # If JSON schema enforcement is supported, keep this for robustness.
        "response_format": {"type": "json_object"},
    }

    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(ASI_ONE_API_URL, headers=headers, json=body)
        resp.raise_for_status()
        data = resp.json()

    # OpenAI-compatible structure
    content = data["choices"][0]["message"]["content"]
    try:
        parsed = json.loads(content)
    except Exception:
        # Some models may wrap JSON in text; try to extract
        start = content.find("{")
        end = content.rfind("}") + 1
        parsed = json.loads(content[start:end])

    # Validate fields and coerce to expected structure
    task = parsed.get("task") or DEFAULT_TASK
    if task not in TASK_MAP:
        task = DEFAULT_TASK
    return {
        "task": task,
        "search_query": parsed.get("search_query") or user_text,
        "inference_input": parsed.get("inference_input") or user_text,
        "needs_inference": bool(parsed.get("needs_inference", True)),
    }


async def analyze_query(user_text: str) -> Dict[str, Any]:
    """Public entrypoint used by the HF pipeline."""
    if ASI_ONE_API_KEY:
        try:
            return await _call_asi_one(user_text)
        except Exception:
            # Fall back silently to keep the agent responsive
            return _fallback_analyze(user_text)
    else:
        return _fallback_analyze(user_text)
