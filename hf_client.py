"""
HuggingFace API client - search models, run inference (text + binary).
Uses PREFERRED_MODELS first, falls back to search results.
Routes text-generation through chat completions API, everything else through
standard inference endpoint.
"""

from __future__ import annotations

import asyncio

import httpx
import requests

from config import (
    BINARY_TASKS,
    CHAT_COMPLETION_TASKS,
    FAL_TASKS,
    HF_API_BASE,
    HF_API_TOKEN,
    HF_CHAT_BASE,
    HF_FAL_BASE,
    HF_INFERENCE_BASE,
    MAX_SEARCH_RESULTS,
    PREFERRED_MODELS,
    TMPFILES_API_URL,
)

SKIP_STATUS_CODES = {404, 410, 403}


async def search_models(
    query: str,
    task: str | None = None,
    limit: int = MAX_SEARCH_RESULTS,
) -> list[dict]:
    """
    Search HuggingFace Hub for models that have active inference providers.
    For chat tasks, searches across all providers.
    For other tasks, searches hf-inference provider first.
    """
    is_chat_task = task in CHAT_COMPLETION_TASKS
    is_fal_task = task in FAL_TASKS

    if is_chat_task:
        provider = "all"
    elif is_fal_task:
        provider = "fal-ai"
    else:
        provider = "hf-inference"

    params: dict = {
        "search": query,
        "sort": "downloads",
        "direction": "-1",
        "limit": limit,
        "inference_provider": provider,
    }
    if task:
        pipeline = "text-generation" if is_chat_task else task
        params["pipeline_tag"] = pipeline

    headers = {}
    if HF_API_TOKEN:
        headers["Authorization"] = f"Bearer {HF_API_TOKEN}"

    async with httpx.AsyncClient() as client:
        resp = await client.get(
            f"{HF_API_BASE}/models",
            params=params,
            headers=headers,
            timeout=30.0,
        )
    resp.raise_for_status()

    models = resp.json()

    if not models and task and provider != "all":
        params["inference_provider"] = "all"
        async with httpx.AsyncClient() as client:
            resp = await client.get(
                f"{HF_API_BASE}/models",
                params=params,
                headers=headers,
                timeout=30.0,
            )
        resp.raise_for_status()
        models = resp.json()

    return [
        {
            "model_id": m.get("modelId", m.get("id", "")),
            "pipeline_tag": m.get("pipeline_tag", "unknown"),
            "downloads": m.get("downloads", 0),
            "likes": m.get("likes", 0),
            "tags": m.get("tags", [])[:8],
        }
        for m in models
    ]


def get_models_to_try(task: str, search_results: list[dict]) -> list[str]:
    """
    Build an ordered list of model IDs to try for inference.
    Preferred (known-working) models first, then search results as fallback.
    """
    model_ids: list[str] = []
    seen: set[str] = set()

    for mid in PREFERRED_MODELS.get(task, []):
        if mid not in seen:
            model_ids.append(mid)
            seen.add(mid)

    for m in search_results:
        mid = m["model_id"]
        if mid not in seen:
            model_ids.append(mid)
            seen.add(mid)

    return model_ids


async def run_inference(model_id: str, payload: dict, task: str = "") -> dict:
    """
    Run inference via HuggingFace.
    - Chat tasks (text-generation, conversational) → nscale chat completions
    - Everything else → hf-inference /models/ endpoint
    """
    if not HF_API_TOKEN:
        raise RuntimeError("HF_API_TOKEN is required for inference")

    headers = {
        "Authorization": f"Bearer {HF_API_TOKEN}",
        "Content-Type": "application/json",
    }

    if task in CHAT_COMPLETION_TASKS:
        return await _run_chat_completion(model_id, payload, task, headers)

    if task in FAL_TASKS:
        return await _run_fal_inference(model_id, payload, task, headers)

    return await _run_standard_inference(model_id, payload, task, headers)


async def _run_chat_completion(
    model_id: str, payload: dict, task: str, headers: dict
) -> dict:
    """Run inference via chat completions API (nscale provider)."""
    user_text = payload.get("inputs", "")
    if isinstance(user_text, dict):
        user_text = str(user_text)

    chat_payload = {
        "model": model_id,
        "messages": [
            {"role": "user", "content": user_text},
        ],
        "max_tokens": payload.get("parameters", {}).get("max_new_tokens", 500),
    }

    temperature = payload.get("parameters", {}).get("temperature")
    if temperature is not None:
        chat_payload["temperature"] = temperature

    async with httpx.AsyncClient() as client:
        resp = await client.post(
            HF_CHAT_BASE,
            json=chat_payload,
            headers=headers,
            timeout=180.0,
        )

    if resp.status_code in SKIP_STATUS_CODES:
        raise RuntimeError(
            f"Model `{model_id}` not available (HTTP {resp.status_code})"
        )

    if resp.status_code == 503:
        return {
            "status": "loading",
            "message": f"Model `{model_id}` is loading. Try again shortly.",
        }

    resp.raise_for_status()

    data = resp.json()
    choices = data.get("choices", [])
    if not choices:
        raise RuntimeError(f"No response from `{model_id}`")

    message = choices[0].get("message", {})
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or ""

    full_text = content.strip()
    if not full_text and reasoning:
        full_text = reasoning.strip()

    return {
        "status": "success",
        "result": [{"generated_text": full_text}],
        "task": task,
        "model": data.get("model", model_id),
    }


async def _run_fal_inference(
    model_id: str, payload: dict, task: str, headers: dict
) -> dict:
    """Run inference via fal-ai provider (for TTS, audio, video)."""
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{HF_FAL_BASE}/{model_id}",
            json=payload,
            headers=headers,
            timeout=300.0,
        )

    if resp.status_code == 402:
        raise RuntimeError(
            f"Model `{model_id}` requires HuggingFace credits. "
            "Add credits at huggingface.co/settings/billing"
        )

    if resp.status_code in SKIP_STATUS_CODES:
        raise RuntimeError(
            f"Model `{model_id}` not available (HTTP {resp.status_code})"
        )

    if resp.status_code in (504, 502):
        raise RuntimeError(
            f"Model `{model_id}` timed out (HTTP {resp.status_code})"
        )

    resp.raise_for_status()

    content_type = resp.headers.get("content-type", "")

    if any(content_type.startswith(t) for t in ("image/", "audio/", "video/")):
        return await _handle_binary(resp.content, content_type, model_id, task)

    if content_type.startswith("application/json"):
        data = resp.json()
        if isinstance(data, dict) and data.get("url"):
            return {
                "status": "success",
                "type": "binary",
                "content_type": "video/mp4" if "video" in task else "audio/wav",
                "url": data["url"],
                "size_bytes": 0,
                "task": task,
            }
        return {"status": "success", "result": data, "task": task}

    return await _handle_binary(resp.content, content_type, model_id, task)


async def _run_standard_inference(
    model_id: str, payload: dict, task: str, headers: dict
) -> dict:
    """Run inference via standard hf-inference /models/ endpoint."""
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{HF_INFERENCE_BASE}/{model_id}",
            json=payload,
            headers=headers,
            timeout=180.0,
        )

    if resp.status_code in SKIP_STATUS_CODES:
        raise RuntimeError(
            f"Model `{model_id}` not available (HTTP {resp.status_code})"
        )

    if resp.status_code in (504, 502):
        raise RuntimeError(
            f"Model `{model_id}` timed out (HTTP {resp.status_code})"
        )

    if resp.status_code == 503:
        try:
            data = resp.json()
            estimated = data.get("estimated_time", "unknown")
        except Exception:
            estimated = "unknown"
        return {
            "status": "loading",
            "message": (
                f"Model `{model_id}` is loading. "
                f"Estimated wait: {estimated}s. Try again shortly."
            ),
        }

    resp.raise_for_status()

    content_type = resp.headers.get("content-type", "")

    if task in BINARY_TASKS or not content_type.startswith("application/json"):
        if any(content_type.startswith(t) for t in ("image/", "audio/", "video/")):
            return await _handle_binary(resp.content, content_type, model_id, task)

    data = resp.json()
    return {"status": "success", "result": data, "task": task}


async def run_inference_with_retry(
    models_to_try: list[str],
    payload: dict,
    task: str,
    logger=None,
) -> tuple[str, dict]:
    """
    Try inference on each model in order until one succeeds.
    Returns (model_id, result) on success.
    """
    errors: list[str] = []

    for model_id in models_to_try:
        try:
            if logger:
                logger.info(f"Trying model: {model_id}")
            result = await run_inference(model_id, payload, task=task)
            return model_id, result
        except Exception as e:
            err_msg = str(e)[:120]
            if logger:
                logger.warning(f"Model {model_id} failed: {err_msg}")
            errors.append(f"`{model_id}`: {err_msg}")

    error_list = "\n".join(f"  - {e}" for e in errors[:5])
    raise RuntimeError(
        f"All {len(models_to_try)} models failed:\n{error_list}"
    )


def _upload_to_tmpfiles(image_bytes: bytes, filename: str = "output.png") -> str:
    """Upload binary content to tmpfiles.org and return a direct HTTPS download URL."""
    resp = requests.post(
        TMPFILES_API_URL,
        files={"file": (filename, image_bytes, "application/octet-stream")},
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()

    raw_url = data.get("data", {}).get("url")
    if not raw_url:
        raise RuntimeError(f"tmpfiles.org returned no URL: {data}")

    return raw_url.replace("http://tmpfiles.org/", "https://tmpfiles.org/dl/")


async def _handle_binary(
    content: bytes, content_type: str, model_id: str, task: str
) -> dict:
    """Upload binary output to tmpfiles.org and return metadata with URL."""
    ext_map = {
        "image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp",
        "audio/flac": ".flac", "audio/wav": ".wav", "audio/mpeg": ".mp3",
        "audio/ogg": ".ogg", "video/mp4": ".mp4",
    }
    mime = content_type.split(";")[0].strip()
    ext = ext_map.get(mime, ".bin")
    filename = f"{task}_{model_id.replace('/', '_')}{ext}"

    url = await asyncio.to_thread(_upload_to_tmpfiles, content, filename)

    return {
        "status": "success",
        "type": "binary",
        "content_type": content_type,
        "url": url,
        "size_bytes": len(content),
        "task": task,
    }


def format_model_list(models: list[dict]) -> str:
    if not models:
        return "No models found for this query."

    lines = ["**Top HuggingFace Models Found:**\n"]
    for i, m in enumerate(models, 1):
        lines.append(
            f"{i}. **{m['model_id']}**\n"
            f"   - Task: `{m['pipeline_tag']}`\n"
            f"   - Downloads: {m['downloads']:,} | Likes: {m['likes']}"
        )
    return "\n".join(lines)


def format_inference_result(model_id: str, result: dict) -> str:
    """Format any inference result for chat display."""
    if result.get("status") == "loading":
        return result["message"]

    if result.get("type") == "binary":
        return _format_binary_result(model_id, result)

    data = result.get("result")

    if isinstance(data, list) and len(data) > 0:
        if isinstance(data[0], list) and len(data[0]) > 0 and isinstance(data[0][0], dict):
            data = data[0]

        first = data[0] if isinstance(data[0], dict) else {}

        if "generated_text" in first:
            return _format_generated_text(model_id, data)
        if "summary_text" in first:
            return f"**Summary by `{model_id}`:**\n\n{first['summary_text']}"
        if "translation_text" in first:
            return f"**Translation by `{model_id}`:**\n\n{first['translation_text']}"
        if "answer" in first:
            score = first.get("score")
            score_str = f" (confidence: {score:.4f})" if score else ""
            return f"**Answer by `{model_id}`:**\n\n{first['answer']}{score_str}"
        if "label" in first and "score" in first:
            return _format_classification(model_id, data)
        if "token_str" in first:
            return _format_fill_mask(model_id, data)
        if "word" in first and "entity_group" in first:
            return _format_ner(model_id, data)
        if "label" in first and "box" in first:
            return _format_object_detection(model_id, data)
        if "score" in first and "mask" in first:
            return _format_segmentation(model_id, data)

        if isinstance(data[0], list):
            return (
                f"**Embeddings by `{model_id}`:**\n\n"
                f"Dimension: {len(data[0])}\n"
                f"First 5: {[round(v, 6) for v in data[0][:5]]}"
            )

    if isinstance(data, dict):
        if "generated_text" in data:
            return f"**Generated by `{model_id}`:**\n\n{data['generated_text']}"
        if "answer" in data:
            score = data.get("score")
            score_str = f" (confidence: {score:.4f})" if score else ""
            return f"**Answer by `{model_id}`:**\n\n{data['answer']}{score_str}"
        if "labels" in data and "scores" in data:
            return _format_zero_shot(model_id, data)

    return f"**Result from `{model_id}`:**\n\n```\n{str(data)[:3000]}\n```"


def _format_binary_result(model_id: str, result: dict) -> str:
    ctype = result.get("content_type", "unknown")
    url = result.get("url", "")
    size_kb = result.get("size_bytes", 0) / 1024
    task = result.get("task", "")

    if "image" in ctype:
        return (
            f"**Image generated by `{model_id}`** ({size_kb:.1f} KB)\n\n"
            f"![Generated Image]({url})\n"
        )

    if "audio" in ctype:
        return (
            f"**Audio generated by `{model_id}`** ({size_kb:.1f} KB)\n\n"
            f"[Download Audio]({url})\n"
        )

    if "video" in ctype:
        return (
            f"**Video generated by `{model_id}`** ({size_kb:.1f} KB)\n\n"
            f"[Download Video]({url})\n"
        )

    return (
        f"**File generated by `{model_id}`** ({size_kb:.1f} KB)\n\n"
        f"[Download File]({url})\n"
    )


def _format_generated_text(model_id: str, data: list[dict]) -> str:
    texts = [item["generated_text"] for item in data if "generated_text" in item]
    combined = "\n\n---\n\n".join(texts)
    return f"**Generated by `{model_id}`:**\n\n{combined}"


def _format_classification(model_id: str, data: list[dict]) -> str:
    lines = [f"**Classification by `{model_id}`:**\n"]
    for item in data[:10]:
        label = item.get("label", "unknown")
        score = item.get("score", 0)
        bar = "█" * int(score * 20)
        lines.append(f"  - {label}: {score:.4f} {bar}")
    return "\n".join(lines)


def _format_fill_mask(model_id: str, data: list[dict]) -> str:
    lines = [f"**Fill-Mask by `{model_id}`:**\n"]
    for item in data[:5]:
        lines.append(f"  - `{item['token_str']}` (score: {item.get('score', 0):.4f})")
    return "\n".join(lines)


def _format_ner(model_id: str, data: list[dict]) -> str:
    lines = [f"**Named Entities by `{model_id}`:**\n"]
    for item in data[:20]:
        entity = item.get("entity_group", item.get("entity", "?"))
        word = item.get("word", "")
        score = item.get("score", 0)
        lines.append(f"  - **{word}** -> `{entity}` ({score:.4f})")
    return "\n".join(lines)


def _format_object_detection(model_id: str, data: list[dict]) -> str:
    lines = [f"**Objects Detected by `{model_id}`:**\n"]
    for item in data[:15]:
        label = item.get("label", "unknown")
        score = item.get("score", 0)
        box = item.get("box", {})
        lines.append(
            f"  - **{label}** ({score:.4f}) "
            f"at [{box.get('xmin')}, {box.get('ymin')}, "
            f"{box.get('xmax')}, {box.get('ymax')}]"
        )
    return "\n".join(lines)


def _format_segmentation(model_id: str, data: list[dict]) -> str:
    lines = [f"**Segmentation by `{model_id}`:**\n"]
    for item in data[:15]:
        label = item.get("label", "unknown")
        score = item.get("score", 0)
        lines.append(f"  - **{label}** ({score:.4f})")
    return "\n".join(lines)


def _format_zero_shot(model_id: str, data: dict) -> str:
    labels = data.get("labels", [])
    scores = data.get("scores", [])
    lines = [f"**Zero-Shot Classification by `{model_id}`:**\n"]
    for label, score in zip(labels, scores):
        bar = "█" * int(score * 20)
        lines.append(f"  - {label}: {score:.4f} {bar}")
    return "\n".join(lines)
