"""HuggingFace inference pipeline — shared by chat (free) and payment (paid) flows."""

from __future__ import annotations

from hf_client import (
    format_inference_result,
    format_model_list,
    get_models_to_try,
    run_inference_with_retry,
    search_models,
)
from query_analyzer import analyze_query


async def run_hf_pipeline(user_text: str, logger=None) -> str:
    """
    Run full HF agent pipeline for a user query.
    Returns the reply text to send to the user.
    """
    try:
        analysis = await analyze_query(user_text)
    except Exception as e:
        if logger:
            logger.error(f"Query analysis failed: {e}")
        return "Sorry, couldn't understand your query. Please try again."

    task = analysis.get("task", "text-generation")
    search_q = analysis.get("search_query", user_text[:50])
    inference_input = analysis.get("inference_input", user_text)
    needs_inference = analysis.get("needs_inference", True)

    if logger:
        logger.info(f"Pipeline: task={task}, search={search_q}, run={needs_inference}")

    try:
        models = await search_models(query=search_q, task=task)
    except Exception as e:
        if logger:
            logger.error(f"Model search failed: {e}")
        models = []

    if not models:
        try:
            models = await search_models(query=search_q, task=None)
        except Exception:
            pass

    if not needs_inference:
        if models:
            return format_model_list(models)
        return f"No models found for \"{search_q}\". Try a different query."

    models_to_try = get_models_to_try(task, models)

    if not models_to_try:
        return f"No models available for task `{task}`. Try a different query."

    payload = _build_payload(task, inference_input)

    try:
        used_model, result = await run_inference_with_retry(
            models_to_try=models_to_try,
            payload=payload,
            task=task,
            logger=logger,
        )
        return format_inference_result(used_model, result)
    except RuntimeError as e:
        if logger:
            logger.error(f"All models failed: {e}")
        return "Sorry, couldn't process your request right now. Please try again."


def _build_payload(task: str, text: str) -> dict:
    if task == "question-answering":
        parts = text.split("\n", 1)
        if len(parts) == 2:
            return {"inputs": {"question": parts[0], "context": parts[1]}}
        return {"inputs": {"question": text, "context": text}}

    if task == "zero-shot-classification":
        return {
            "inputs": text,
            "parameters": {
                "candidate_labels": [
                    "positive", "negative", "neutral",
                    "happy", "sad", "angry", "surprise",
                ]
            },
        }

    if task in ("text-generation", "conversational"):
        return {
            "inputs": text,
            "parameters": {
                "max_new_tokens": 300,
                "temperature": 0.7,
                "do_sample": True,
            },
        }

    if task == "summarization":
        return {
            "inputs": text,
            "parameters": {"max_length": 250, "min_length": 30},
        }

    if task == "text-to-image":
        return {"inputs": text}

    if task in ("text-to-speech", "text-to-audio"):
        return {"inputs": text}

    if task == "text-to-video":
        return {"inputs": text}

    if task == "table-question-answering":
        return {"inputs": {"query": text, "table": {}}}

    return {"inputs": text}
