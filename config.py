"""
Configuration and environment variables for the HuggingFace Agent.
"""

import os

from dotenv import load_dotenv

load_dotenv()

HF_API_TOKEN = (os.getenv("HF_API_TOKEN") or "").strip()
ASI_ONE_API_KEY = (os.getenv("ASI_ONE_API_KEY") or "").strip()

HF_API_BASE = "https://huggingface.co/api"
HF_INFERENCE_BASE = "https://router.huggingface.co/hf-inference/models"
HF_FAL_BASE = "https://router.huggingface.co/fal-ai/models"
HF_CHAT_BASE = "https://router.huggingface.co/nscale/v1/chat/completions"
ASI_ONE_API_URL = "https://api.asi1.ai/v1/chat/completions"

TMPFILES_API_URL = "https://tmpfiles.org/api/v1/upload"

CHAT_COMPLETION_TASKS = {
    "text-generation",
    "conversational",
    "code-generation",
}

# Tasks that need fal-ai provider (not available on free hf-inference)
FAL_TASKS = {
    "text-to-speech",
    "text-to-audio",
    "text-to-video",
}

TASK_MAP = {
    # ── Text ──
    "text-generation": "text-generation",
    "text2text-generation": "text2text-generation",
    "summarization": "summarization",
    "translation": "translation",
    "question-answering": "question-answering",
    "fill-mask": "fill-mask",
    "sentence-similarity": "sentence-similarity",
    "text-classification": "text-classification",
    "token-classification": "token-classification",
    "conversational": "conversational",
    "feature-extraction": "feature-extraction",
    "zero-shot-classification": "zero-shot-classification",
    "table-question-answering": "table-question-answering",
    # ── Image ──
    "text-to-image": "text-to-image",
    "image-to-text": "image-to-text",
    "image-classification": "image-classification",
    "image-segmentation": "image-segmentation",
    "image-to-image": "image-to-image",
    "object-detection": "object-detection",
    "depth-estimation": "depth-estimation",
    "visual-question-answering": "visual-question-answering",
    # ── Audio ──
    "text-to-speech": "text-to-speech",
    "text-to-audio": "text-to-audio",
    "automatic-speech-recognition": "automatic-speech-recognition",
    "audio-classification": "audio-classification",
    "audio-to-audio": "audio-to-audio",
    # ── Video ──
    "text-to-video": "text-to-video",
    "video-classification": "video-classification",
    # ── Document ──
    "document-question-answering": "document-question-answering",
    # ── Code ──
    "code-generation": "text-generation",
    # ── Other ──
    "tabular-classification": "tabular-classification",
    "tabular-regression": "tabular-regression",
    "reinforcement-learning": "reinforcement-learning",
}

# Verified working models on HuggingFace Inference Providers.
PREFERRED_MODELS = {
    # ── Text gen (via nscale chat completions) ──
    "text-generation": [
        "Qwen/Qwen3-8B",
        "meta-llama/Llama-3.1-8B-Instruct",
        "Qwen/Qwen2.5-7B-Instruct",
    ],
    "conversational": [
        "Qwen/Qwen3-8B",
        "meta-llama/Llama-3.1-8B-Instruct",
    ],
    # ── Image (verified on hf-inference router) ──
    "text-to-image": [
        "black-forest-labs/FLUX.1-schnell",
        "stabilityai/stable-diffusion-xl-base-1.0",
        "stabilityai/stable-diffusion-3-medium-diffusers",
    ],
    # ── Audio (via fal-ai provider) ──
    "text-to-speech": [
        "hexgrad/Kokoro-82M",
        "ResembleAI/chatterbox",
        "nari-labs/Dia-1.6B",
    ],
    "text-to-audio": [
        "facebook/musicgen-small",
    ],
    # ── Video (via fal-ai provider) ──
    "text-to-video": [
        "Wan-AI/Wan2.1-T2V-1.3B",
        "Wan-AI/Wan2.1-T2V-14B",
        "Lightricks/LTX-Video-0.9.7-distilled",
    ],
    # ── Text2Text ──
    "text2text-generation": [
        "google-t5/t5-base",
        "google-t5/t5-small",
    ],
    # ── Summarization ──
    "summarization": [
        "facebook/bart-large-cnn",
        "sshleifer/distilbart-cnn-12-6",
        "google/pegasus-xsum",
    ],
    # ── Translation ──
    "translation": [
        "google-t5/t5-base",
        "google-t5/t5-small",
        "Helsinki-NLP/opus-mt-en-ru",
        "Helsinki-NLP/opus-mt-fr-en",
    ],
    # ── Classification ──
    "text-classification": [
        "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        "cardiffnlp/twitter-roberta-base-sentiment-latest",
        "ProsusAI/finbert",
    ],
    "zero-shot-classification": [
        "facebook/bart-large-mnli",
        "MoritzLaurer/deberta-v3-large-zeroshot-v2.0",
    ],
    # ── Token / NER ──
    "token-classification": [
        "dslim/bert-base-NER",
        "dbmdz/bert-large-cased-finetuned-conll03-english",
    ],
    # ── Fill Mask ──
    "fill-mask": [
        "google-bert/bert-base-uncased",
        "FacebookAI/roberta-base",
        "FacebookAI/roberta-large",
    ],
    # ── QA ──
    "question-answering": [
        "deepset/roberta-base-squad2",
        "distilbert/distilbert-base-cased-distilled-squad",
    ],
    # ── Image understanding ──
    "image-classification": [
        "google/vit-base-patch16-224",
        "apple/mobilevit-small",
    ],
    "object-detection": [
        "facebook/detr-resnet-50",
        "facebook/detr-resnet-101",
    ],
    "image-segmentation": [
        "nvidia/segformer-b0-finetuned-ade-512-512",
        "facebook/mask2former-swin-large-coco-panoptic",
    ],
    # ── Sentence similarity ──
    "sentence-similarity": [
        "sentence-transformers/all-MiniLM-L6-v2",
        "sentence-transformers/all-mpnet-base-v2",
    ],
    "feature-extraction": [
        "sentence-transformers/all-MiniLM-L6-v2",
    ],
}

BINARY_TASKS = {
    "text-to-image",
    "text-to-speech",
    "text-to-audio",
    "text-to-video",
    "image-to-image",
    "audio-to-audio",
    "depth-estimation",
}

DEFAULT_TASK = "text-generation"
MAX_SEARCH_RESULTS = 5
