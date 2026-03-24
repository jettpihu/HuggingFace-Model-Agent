"""
Analyze user queries using ASI:One to determine the best HuggingFace
task pipeline and search keywords. Supports ALL modalities.
"""

from __future__ import annotations

import json

import httpx

from config import ASI_ONE_API_KEY, ASI_ONE_API_URL, DEFAULT_TASK, TASK_MAP

ANALYZER_PROMPT = """\
You are an expert HuggingFace model selector. Given ANY user query, determine:
1. The best HuggingFace pipeline task
2. Concise search keywords to find the right model
3. The inference input

Valid pipeline tasks: {tasks}

Respond ONLY with valid JSON (no markdown, no extra text):
{{
  "task": "<pipeline_tag>",
  "search_query": "<keywords to search models on HuggingFace>",
  "inference_input": "<the input to send to the model>",
  "needs_inference": true
}}

Set needs_inference to false ONLY if the user is asking about models (not running one).

Examples across ALL modalities:

TEXT:
- "Summarize: AI is changing the world..." → {{"task": "summarization", "search_query": "summarization", "inference_input": "AI is changing the world...", "needs_inference": true}}
- "Translate hello to French" → {{"task": "translation", "search_query": "translation english french", "inference_input": "hello", "needs_inference": true}}
- "What is the sentiment of: I love this!" → {{"task": "text-classification", "search_query": "sentiment analysis", "inference_input": "I love this!", "needs_inference": true}}
- "Write a story about dragons" → {{"task": "text-generation", "search_query": "text generation creative", "inference_input": "Once upon a time, a dragon", "needs_inference": true}}
- "Explain quantum computing" → {{"task": "text-generation", "search_query": "text generation instruct", "inference_input": "Explain quantum computing in simple words", "needs_inference": true}}
- "What is machine learning?" → {{"task": "text-generation", "search_query": "text generation instruct", "inference_input": "What is machine learning?", "needs_inference": true}}
- "Find named entities in: Elon Musk founded SpaceX in California" → {{"task": "token-classification", "search_query": "named entity recognition", "inference_input": "Elon Musk founded SpaceX in California", "needs_inference": true}}
- "The capital of France is [MASK]" → {{"task": "fill-mask", "search_query": "fill mask bert", "inference_input": "The capital of France is [MASK].", "needs_inference": true}}

IMAGE:
- "Generate an image of a sunset over mountains" → {{"task": "text-to-image", "search_query": "stable diffusion text to image", "inference_input": "a beautiful sunset over mountains, high quality, detailed", "needs_inference": true}}
- "Create a picture of a cat wearing a hat" → {{"task": "text-to-image", "search_query": "text to image generation", "inference_input": "a cat wearing a top hat, cute, detailed", "needs_inference": true}}
- "Draw a futuristic city" → {{"task": "text-to-image", "search_query": "text to image", "inference_input": "a futuristic city with flying cars, neon lights, cyberpunk style", "needs_inference": true}}

AUDIO / VOICE:
- "Convert this text to speech: Hello world" → {{"task": "text-to-speech", "search_query": "text to speech", "inference_input": "Hello world", "needs_inference": true}}
- "Read aloud: Welcome to the future" → {{"task": "text-to-speech", "search_query": "text to speech tts", "inference_input": "Welcome to the future", "needs_inference": true}}
- "Generate music about rain" → {{"task": "text-to-audio", "search_query": "text to audio music generation", "inference_input": "gentle rain sounds with soft piano music", "needs_inference": true}}

CODE:
- "Write a Python function to sort a list" → {{"task": "text-generation", "search_query": "code generation python", "inference_input": "# Python function to sort a list\\ndef sort_list(", "needs_inference": true}}
- "Generate JavaScript code for fetch API" → {{"task": "text-generation", "search_query": "code generation javascript", "inference_input": "// JavaScript fetch API example\\nconst fetchData = async (", "needs_inference": true}}

DOCUMENT / QA:
- "Answer from this table: ..." → {{"task": "table-question-answering", "search_query": "table question answering", "inference_input": "...", "needs_inference": true}}

DISCOVERY:
- "What are the best models for image generation?" → {{"task": "text-to-image", "search_query": "text to image generation", "inference_input": "", "needs_inference": false}}
- "Show me top speech recognition models" → {{"task": "automatic-speech-recognition", "search_query": "speech recognition whisper", "inference_input": "", "needs_inference": false}}
"""


async def analyze_query(user_text: str) -> dict:
    """
    Use ASI:One to analyze the user query and determine which
    HuggingFace task and model to use.
    """
    if not ASI_ONE_API_KEY:
        return _fallback_analysis(user_text)

    tasks_str = ", ".join(TASK_MAP.keys())
    system = ANALYZER_PROMPT.format(tasks=tasks_str)

    payload = {
        "model": "asi1",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_text},
        ],
        "temperature": 0.0,
        "max_tokens": 500,
        "stream": False,
    }

    headers = {
        "Authorization": f"Bearer {ASI_ONE_API_KEY}",
        "Content-Type": "application/json",
    }

    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                ASI_ONE_API_URL,
                json=payload,
                headers=headers,
                timeout=60.0,
            )
        resp.raise_for_status()

        data = resp.json()
        content = data["choices"][0]["message"]["content"].strip()

        content = content.strip("`").strip()
        if content.startswith("json"):
            content = content[4:].strip()

        result = json.loads(content)

        if result.get("task") not in TASK_MAP:
            result["task"] = DEFAULT_TASK

        return result

    except Exception:
        return _fallback_analysis(user_text)


def _fallback_analysis(user_text: str) -> dict:
    """Keyword-based fallback when ASI:One is unavailable."""
    text_lower = user_text.lower()

    task_keywords = {
        # Text tasks
        "summarization": [
            "summarize", "summary", "summarise", "tldr", "shorten", "brief",
        ],
        "translation": [
            "translate", "translation", "convert to english", "convert to french",
            "convert to hindi", "convert to spanish", "in french", "in hindi",
            "in spanish", "in german", "in japanese", "in chinese",
        ],
        "text-classification": [
            "classify", "sentiment", "category", "emotion", "positive or negative",
            "toxic", "spam", "hate speech", "detect",
        ],
        "question-answering": [
            "answer the question", "given the context", "based on the passage",
            "reading comprehension",
        ],
        "fill-mask": [
            "fill in", "fill mask", "[mask]", "<mask>", "complete the blank",
        ],
        "text-generation": [
            "explain", "what is", "define", "how does", "how to", "tell me about",
            "describe", "elaborate",
        ],
        "token-classification": [
            "ner", "named entity", "entity recognition", "find entities",
            "extract entities", "person location organization",
        ],
        "zero-shot-classification": [
            "zero shot", "zero-shot", "classify without training",
        ],
        "sentence-similarity": [
            "similarity", "how similar", "compare sentences", "semantic similarity",
        ],
        "table-question-answering": [
            "table question", "answer from table", "query table",
        ],
        # Image tasks
        "text-to-image": [
            "generate image", "create image", "draw", "picture of", "make image",
            "generate art", "create art", "paint", "illustration of", "photo of",
            "render", "design a", "visualize", "imagine",
        ],
        "image-classification": [
            "classify image", "what is in this image", "identify image",
            "recognize image",
        ],
        "object-detection": [
            "detect objects", "find objects", "object detection", "bounding box",
        ],
        "image-segmentation": [
            "segment image", "image segmentation", "pixel classification",
        ],
        "image-to-text": [
            "describe image", "caption image", "image caption", "ocr",
            "read text from image", "image to text",
        ],
        "depth-estimation": [
            "depth estimation", "depth map", "estimate depth",
        ],
        # Audio tasks
        "text-to-speech": [
            "text to speech", "tts", "read aloud", "speak this", "say this",
            "convert to speech", "voice", "read out", "pronounce",
            "generate speech", "generate voice",
        ],
        "text-to-audio": [
            "generate music", "create music", "make sound", "audio of",
            "generate audio", "sound effect", "music about",
        ],
        "automatic-speech-recognition": [
            "speech recognition", "transcribe", "speech to text", "stt",
            "voice to text", "asr",
        ],
        "audio-classification": [
            "classify audio", "audio classification", "identify sound",
            "what sound",
        ],
        # Video tasks
        "text-to-video": [
            "generate video", "create video", "make video", "video of",
            "animate",
        ],
        # Code tasks
        "code-generation": [
            "write code", "generate code", "code for", "program",
            "function to", "script to", "implement", "coding",
            "python function", "javascript function", "write a function",
        ],
    }

    for task, keywords in task_keywords.items():
        if any(kw in text_lower for kw in keywords):
            search_q = task.replace("-", " ")
            if task == "code-generation":
                search_q = "code generation"
                task = "text-generation"
            return {
                "task": task,
                "search_query": search_q,
                "inference_input": user_text,
                "needs_inference": True,
            }

    return {
        "task": DEFAULT_TASK,
        "search_query": "text generation",
        "inference_input": user_text,
        "needs_inference": True,
    }
