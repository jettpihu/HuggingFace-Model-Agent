# HuggingFace Model Agent

An AI agent built with **uAgents** that automatically searches HuggingFace for the best model based on your query, runs inference, and returns results — all through **ASI:One** chat.

Supports **text, image generation, audio, code, NER, translation, summarization**, and more.

## Architecture

### System overview

```mermaid
flowchart TB
    subgraph Client["ASI:One / Agentverse"]
        U[User chat]
    end

    subgraph Agent["agent.py"]
        A[uAgent]
    end

    subgraph Protocols["Protocols"]
        CP[chat_proto]
        PP[payment.py]
    end

    subgraph Core["Inference"]
        HP[hf_pipeline.py]
        QA[query_analyzer]
        HC[hf_client]
    end

    subgraph External["External APIs"]
        ASI[ASI:One API]
        HF[HuggingFace Router]
        TMP[tmpfiles.org]
        CHAIN[Fetch ledger / FET]
    end

    U --> A
    A --> CP
    A --> PP
    CP --> HP
    PP --> HP
    HP --> QA
    HP --> HC
    QA --> ASI
    HC --> HF
    HC --> TMP
    PP --> CHAIN
```

### Component diagram

```mermaid
flowchart LR
    subgraph Entry
        agent[agent.py]
    end

    subgraph Chat["Chat path"]
        chat[chat_proto.py]
        free{Free quota?}
    end

    subgraph Pay["Payment path"]
        pay[payment.py]
        verify[FET verify]
    end

    subgraph Shared["Shared pipeline"]
        pipe[hf_pipeline.py]
    end

    agent --> chat
    agent --> pay
    chat --> free
    free -->|yes| pipe
    free -->|no| pay
    pay --> verify
    verify --> pipe
```

## Pricing (payment protocol)

Same pattern as **fet-example** in the Fetch.ai Innovation Lab examples (`innovation-lab-examples-1/fet-example`):

| Rule | Default |
|------|---------|
| Free queries per user | **3** (configurable via `FREE_QUERIES`) |
| After free quota | **0.01 FET** per query (configurable via `PAYMENT_FET_AMOUNT`) |
| Payment method | **FET direct** (`fet_direct`) via Agentverse |

Flow:

1. **Queries 1–3:** Inference runs immediately (no payment).
2. **Query 4+:** The agent sends a payment request for `0.01 FET`. After you pay and the transaction is verified on-chain, the stored query runs.

Environment variables:

- `FREE_QUERIES` — number of free queries per user (default `3`).
- `PAYMENT_FET_AMOUNT` — FET amount per paid query (default `0.01`).
- `FET_USE_TESTNET` — `true` for Fetch testnet (default), `false` for mainnet.

Verification uses **cosmpy** (`LedgerClient`) like the fet-example, to verify the transfer to the agent wallet.

## Files

| File | Purpose |
|------|---------|
| `agent.py` | Main entry point — registers chat + payment protocols |
| `chat_proto.py` | Chat handler — free quota, then payment request |
| `payment.py` | Payment protocol — `RequestPayment`, `CommitPayment`, FET verification |
| `hf_pipeline.py` | Shared inference pipeline (used for free and paid runs) |
| `hf_agent_shared.py` | `create_text_chat` helper (unique name — avoids `shared` import clash on Agentverse) |
| `query_analyzer.py` | Uses ASI:One to determine the right HuggingFace task and model |
| `hf_client.py` | HuggingFace API client — model search, inference, tmpfiles |
| `config.py` | Environment variables, task mappings, preferred models |
| `.env` | Your API keys (not committed) |

## Setup

### 1. Clone and install

```bash
cd hf
pip install -r requirements.txt
```

### 2. Get API keys

**HuggingFace Token** (required for inference):
1. Go to [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
2. Click "Create new token"
3. Select type: **Read**
4. Copy the token (starts with `hf_`)

**ASI:One API Key** (for smart query analysis):
1. Go to [asi1.ai](https://asi1.ai)
2. Create an account and generate an API key

### 3. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and paste your keys:

```
HF_API_TOKEN=hf_your_token_here
ASI_ONE_API_KEY=your_asi_one_key_here
```

### 4. Run the agent

```bash
python agent.py
```

The agent will register on Agentverse and be available on ASI:One chat.

## How It Works

1. **User sends a query** via ASI:One chat
2. **Query Analyzer** (powered by ASI:One) determines the best HuggingFace pipeline task (`summarization`, `text-to-image`, `text-generation`, etc.)
3. **Model Search** finds models with active inference providers on HuggingFace, sorted by downloads
4. **Preferred models** (known working) are tried first, then search results as fallback
5. **Inference** runs via HuggingFace Inference Providers:
   - Text generation → `nscale` chat completions API
   - Everything else → `hf-inference` standard endpoint
6. **Result** is formatted and sent back:
   - Text results → displayed inline
   - Images → uploaded to tmpfiles.org, displayed inline via markdown
   - Audio/Video → uploaded to tmpfiles.org, download link provided

### Inference pipeline (sequence)

```mermaid
sequenceDiagram
    participant U as User
    participant C as chat_proto
    participant P as hf_pipeline
    participant Q as query_analyzer
    participant A as ASI:One
    participant H as hf_client
    participant HF as HuggingFace

    U->>C: Chat message
    C->>P: run_hf_pipeline(text)
    P->>Q: analyze_query(text)
    Q->>A: chat completions (JSON task)
    A-->>Q: task + search keywords
    Q-->>P: analysis
    P->>H: search_models + run_inference
    H->>HF: router API
    HF-->>H: result (text / binary)
    H-->>P: formatted result
    P-->>C: reply string
    C-->>U: ChatMessage
```

### Payment flow (paid queries)

```mermaid
sequenceDiagram
    participant U as User
    participant C as chat_proto
    participant P as payment.py
    participant AV as Agentverse
    participant L as Fetch ledger

    U->>C: Query (after free quota)
    C->>C: Store prompt in storage
    C->>P: RequestPayment (0.01 FET)
    P->>AV: Payment request UI
    U->>AV: Pay with FET wallet
    AV->>P: CommitPayment + tx id
    P->>L: Verify transaction (cosmpy)
    L-->>P: OK
    P->>P: CompletePayment
    P->>P: generate_response_after_payment
    P->>U: HF pipeline result
```

## Example Queries

### Text Generation

| Query | What it does |
|-------|-------------|
| `Write a story about a robot who learns to cook` | Generates creative text using Qwen3-8B |
| `Write a Python function to reverse a string` | Generates code using LLM |
| `Explain quantum computing in simple words` | Generates an explanation |

### Summarization

| Query | What it does |
|-------|-------------|
| `Summarize: Artificial intelligence is a branch of computer science that aims to create intelligent machines. These machines can perform tasks that typically require human intelligence such as visual perception, speech recognition, decision-making, and language translation.` | Summarizes text using facebook/bart-large-cnn |
| `TLDR: The quick brown fox jumps over the lazy dog. This sentence contains every letter of the English alphabet and is commonly used for testing fonts and keyboards.` | Short summary |

### Translation

| Query | What it does |
|-------|-------------|
| `Translate to French: Good morning, how are you?` | Translates English to French |
| `Translate to Spanish: The weather is beautiful today` | Translates to Spanish |
| `Convert to German: I love programming` | Translates to German |

### Sentiment / Classification

| Query | What it does |
|-------|-------------|
| `Sentiment of: I absolutely love this product! Best purchase ever!` | Detects positive/negative sentiment |
| `Classify: The stock market crashed today after unexpected news` | Classifies text sentiment |
| `Detect emotion: I am so frustrated with this service` | Emotion detection |

### Named Entity Recognition (NER)

| Query | What it does |
|-------|-------------|
| `Find entities in: Elon Musk founded SpaceX in California in 2002` | Extracts Person, Organization, Location |
| `Extract entities: Apple Inc. was founded by Steve Jobs in Cupertino` | Identifies named entities |

### Fill Mask

| Query | What it does |
|-------|-------------|
| `The capital of France is [MASK].` | Fills in the blank → "Paris" |
| `Python is a [MASK] programming language.` | Predicts the masked word |

### Question Answering

| Query | What it does |
|-------|-------------|
| `Answer the question: What is the largest planet?\nThe largest planet in our solar system is Jupiter, which has a diameter of about 139,820 kilometers.` | Extracts answer from context |

### Zero-Shot Classification

| Query | What it does |
|-------|-------------|
| `Zero-shot classify: The new iPhone has amazing camera quality` | Classifies without pre-training |

### Image Generation

| Query | What it does |
|-------|-------------|
| `Generate an image of a sunset over mountains` | Creates image using FLUX.1-schnell |
| `Draw a cute cat wearing sunglasses` | Generates cat image |
| `Create art of a futuristic city in cyberpunk style` | Generates cyberpunk art |
| `Picture of a dragon flying over a castle` | Generates fantasy art |

Images are displayed inline in ASI:One chat via tmpfiles.org upload.

### Text to Speech / Audio

| Query | What it does |
|-------|-------------|
| `Convert to speech: Welcome to the future of AI` | Generates speech audio |
| `Read aloud: Hello world, this is a test` | Text-to-speech conversion |
| `Generate music about gentle rain` | Creates music/audio |

Audio files are uploaded to tmpfiles.org with a download link.

### Model Discovery (no inference)

| Query | What it does |
|-------|-------------|
| `What are the best models for image generation?` | Lists top text-to-image models |
| `Show me top speech recognition models` | Lists ASR models |
| `Best models for sentiment analysis` | Lists classification models |
| `Find NER models` | Lists token-classification models |

## Supported Tasks

| Category | Tasks |
|----------|-------|
| **Text** | text-generation, summarization, translation, text-classification, token-classification, fill-mask, question-answering, zero-shot-classification, text2text-generation, sentence-similarity, feature-extraction |
| **Image** | text-to-image, image-classification, object-detection, image-segmentation, image-to-text, depth-estimation |
| **Audio** | text-to-speech, text-to-audio, automatic-speech-recognition, audio-classification |
| **Video** | text-to-video, video-classification |
| **Code** | code generation (via text-generation pipeline) |

## API Routing

The agent uses different HuggingFace router endpoints depending on task:

| Task Type | Endpoint | Provider |
|-----------|----------|----------|
| Text Generation / Chat | `router.huggingface.co/nscale/v1/chat/completions` | nscale |
| All other tasks | `router.huggingface.co/hf-inference/models/{model}` | hf-inference |
| TTS / audio / video (optional) | `router.huggingface.co/fal-ai/models/{model}` | fal-ai (credits) |

### Routing decision (flowchart)

```mermaid
flowchart TD
    Q[User query] --> A[query_analyzer + task]
    A --> T{Task type?}

    T -->|text-generation / chat| N[nscale /v1/chat/completions]
    T -->|text-to-speech / audio / video| F[fal-ai /models/...]
    T -->|summarization, image, NER, ...| H[hf-inference /models/...]

    N --> R[Response]
    F --> R
    H --> R

    R --> B{Binary output?}
    B -->|yes| TMP[tmpfiles.org upload]
    B -->|no| OUT[Text reply]
    TMP --> OUT
```

## Preferred Models

These verified working models are tried first before search results:

| Task | Models |
|------|--------|
| Text Generation | Qwen/Qwen3-8B, meta-llama/Llama-3.1-8B-Instruct |
| Image Generation | black-forest-labs/FLUX.1-schnell, stabilityai/stable-diffusion-xl-base-1.0 |
| Summarization | facebook/bart-large-cnn, sshleifer/distilbart-cnn-12-6 |
| Translation | google-t5/t5-base, Helsinki-NLP/opus-mt-en-ru |
| Classification | distilbert-base-uncased-finetuned-sst-2-english |
| NER | dslim/bert-base-NER |
| Fill Mask | google-bert/bert-base-uncased |
| QA | deepset/roberta-base-squad2 |
| TTS | hexgrad/Kokoro-82M |
| Zero-Shot | facebook/bart-large-mnli |

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `HF_API_TOKEN not set` | Add your HuggingFace token to `.env` |
| `ASI_ONE_API_KEY not set` | Agent will use keyword-based fallback (still works, less accurate) |
| `Model not available (HTTP 410)` | Model removed from HF inference; agent auto-retries next model |
| `Model is loading` | Model is cold-starting; try again in 30-60 seconds |
| `All models failed` | Try rephrasing your query or use a different task type |
