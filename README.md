# MMU-RAGent Competition Submission

Full system implementation for the **Text-to-Text Retrieval-Augmented Generation (RAG)** track of the MMU-RAGent competition.

## 🏗️ System Architecture

```
┌─────────────┐
│   Query     │
└──────┬──────┘
       │
       ▼
┌─────────────────────────────────────────┐
│          Document Retrieval             │
│  ┌────────────────────────────────┐     │
│  │  CLUEWEB22_FINEWEB_API         │     │
│  │                                │     │
│  └────────────────────────────────┘     │
└──────────────┬──────────────────────────┘
               │
               ▼
        ┌──────────────┐
        │   Top-K      │
        │  Chunks      │
        └──────┬───────┘
               │
               ▼
┌──────────────────────────────────────────┐
│      Answer Generation                   │
│  ┌────────────────────────────────┐      │
│  │  deepseek-ai/DeepSeek-R1-Distill-
|  |   Qwen-7B (8-bit)              │      │
│  │  or Mistral-7B / Llama2-7B     │      │
│  └────────────────────────────────┘      │
└──────────────┬───────────────────────────┘
               │
               ▼
        ┌──────────────┐
        │  Response    │
        │ (Streaming)  │
        └──────────────┘
```

## 📋 Components

### Core Modules

- **loader.py**: Document loading from JSON/text files
- **cleaner.py**: Text cleaning and normalization
- **tokenizer.py**: Token-based text processing
- **chunker.py**: Document chunking with overlap (512 tokens, 128 overlap)
- **indexer.py**: FAISS vector index creation and management
- **retriever.py**: Semantic search and chunk retrieval
- **generator.py**: Answer generation using local LLM
- **pipeline.py**: Main orchestration logic

### API Endpoints

#### `GET /`
Health check endpoint.

**Response:**
```json
{
  "status": "healthy",
  "service": "MMU-RAGent Text-to-Text RAG",
  "version": "1.0.0",
  "indexed": true
}
```

#### `POST /run`
Streaming endpoint using Server-Sent Events (SSE).

**Request:**
```json
{
  "query": "What is artificial intelligence?",
  "iid": "optional_identifier"
}
```

**Response (SSE Stream):**
```
data: {"intermediate_steps": "step1|||---|||step2", "final_report": "", "is_intermediate": true, "complete": false, "citations": []}

data: {"intermediate_steps": "", "final_report": "Artificial Intelligence", "is_intermediate": false, "complete": false, "citations": [...]}

data: {"intermediate_steps": "", "final_report": " refers to...", "is_intermediate": false, "complete": false, "citations": [...]}

data: {"intermediate_steps": "", "final_report": "", "is_intermediate": false, "complete": true, "citations": [...]}
```

#### `POST /evaluate`
Non-streaming evaluation endpoint.

**Request:**
```json
{
  "query": "What is machine learning?",
  "iid": "eval_001"
}
```

**Response:**
```json
{
  "iid": "eval_001",
  "answer": "Machine learning is a subset of artificial intelligence...",
  "citations": [
    {
      "source": "Machine Learning Fundamentals",
      "chunk_id": "ml_basics_002_0",
      "score": 0.85,
      "text": "Machine learning is a subset..."
    }
  ]
}
```

## 🚀 Quick Start

### Prerequisites

- Docker
- NVIDIA GPU with 24GB VRAM (recommended)
- NVIDIA Docker runtime

### Build Docker Image

```bash
# Clone/navigate to the project directory
cd mmu-ragent-submission

# Build the Docker image (may take 10-15 minutes)
docker build -t mmu-ragent:latest .
```

### Run the Container

#### With GPU (Recommended):
```bash
docker run -d \
  --name mmu-ragent \
  --gpus all \
  -p 5010:5010 \
  -v $(pwd)/data:/app/data \
  mmu-ragent:latest
```

#### CPU Only:
```bash
docker run -d \
  --name mmu-ragent \
  -p 5010:5010 \
  -v $(pwd)/data:/app/data \
  mmu-ragent:latest
```

### Check Logs

```bash
docker logs -f mmu-ragent
```

Wait for the message: `RAG system ready`

## 🧪 Testing

### Local Testing Script

```bash
# Make sure the server is running first
python local_test.py
```

### Manual Testing

#### Test Health Check
```bash
curl http://localhost:5010/
```

#### Test Streaming Endpoint
```bash
curl -X POST http://localhost:5010/run \
  -H "Content-Type: application/json" \
  -d '{"question": "What is artificial intelligence?", "iid": "test_001"}' \
  --no-buffer
```

#### Test Evaluate Endpoint
```bash
curl -X POST http://localhost:5010/evaluate \
  -H "Content-Type: application/json" \
  -d '{"query": "Explain machine learning", "iid": "eval_001"}'
```

## 📁 Project Structure

```
mmu-ragent-submission/
├── Dockerfile                      # Container configuration
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── .dockerignore                   # Docker ignore patterns
├── app.py                          # FastAPI server
├── config.py                       # Configuration management
├── local_test.py                   # Local testing script
├── data/
│   ├── documents/                  # Input documents
│   │   └── sample_docs.json       # Sample dataset
│   └── index/                      # FAISS index storage
├── rag/
│   ├── __init__.py
│   ├── pipeline.py                 # Main RAG orchestration
│   ├── loader.py                   # Document loading
│   ├── cleaner.py                  # Text cleaning
│   ├── tokenizer.py                # Tokenization
│   ├── chunker.py                  # Document chunking
│   ├── indexer.py                  # FAISS indexing
│   ├── retriever.py                # Vector retrieval
│   └── generator.py                # Answer generation
└── utils/
    ├── __init__.py
    └── streaming.py                # SSE streaming utilities
```

## ⚙️ Configuration

Edit `config.py` to customize:

```python
# Model configurations

GENERATOR_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"

# Chunking parameters
CHUNK_SIZE = 512        # tokens
CHUNK_OVERLAP = 128     # tokens

# Retrieval parameters
TOP_K = 5
SIMILARITY_THRESHOLD = 0.3

# Generation parameters
MAX_NEW_TOKENS = 1024
TEMPERATURE = 0.7
TOP_P = 0.9
```

### Alternative Models

For more powerful generation (requires more VRAM):

```python
# Uncomment in config.py:
GENERATOR_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
# or
GENERATOR_MODEL = "meta-llama/Llama-2-7b-chat-hf"
```


## 🔧 Troubleshooting

### Out of Memory

- Reduce `CHUNK_SIZE` in `config.py`
- Enable 4-bit quantization: `USE_4BIT = True`
- Use TinyLlama instead of larger models
- Reduce `TOP_K` for fewer retrieved chunks

### Slow Generation

- Ensure GPU is being used: check `docker logs`
- Enable 8-bit quantization: `USE_8BIT = True`
- Reduce `MAX_NEW_TOKENS`


## 🏆 Competition Compliance

✅ **Full System Submission Guidelines:**
- Containerized with Docker
- Exposes `/run` (streaming) and `/evaluate` (non-streaming) endpoints
- Uses SSE for streaming with correct format
- Returns proper JSON structure with citations
- Supports GPU acceleration
- Image size < 20 GB
- Runs on single 24GB GPU

✅ **RAG Requirements:**
- Local/open-source models (CLUEWEB22_FINEWEB_API dependencies)
- Token-based chunking with overlap
- Citation support

## 📝 License

This implementation is for the MMU-RAGent competition. Please refer to competition rules for usage terms.

## 🤝 Support

For issues or questions:
1. Check logs: `docker logs mmu-ragent`
2. Review configuration in `config.py`
3. Test with `local_test.py`
4. Consult competition documentation

## 🔗 References

- Competition: https://agi-lti.github.io/MMU-RAGent/
- Starter Code: https://github.com/AGI-LTI/MMU-RAG-Starter
- Transformers: https://huggingface.co/docs/transformers