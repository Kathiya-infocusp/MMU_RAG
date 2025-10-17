import os
from pathlib import Path

class Config:
    # Paths
    BASE_DIR = Path(__file__).parent
    DATA_DIR = BASE_DIR / "data"
    DOCS_DIR = DATA_DIR / "documents"
    INDEX_DIR = DATA_DIR / "index"
    
    # Model configurations
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # Lightweight embedder
    # GENERATOR_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # Fits in 24GB with headroom 
    GENERATOR_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    
    # Alternative larger models (uncomment if more VRAM available)
    # GENERATOR_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
    # GENERATOR_MODEL = "meta-llama/Llama-2-7b-chat-hf"
    
    # Quantization
    USE_8BIT = True  # Use 8-bit quantization to save VRAM
    USE_4BIT = False  # More aggressive quantization
    
    # Chunking parameters
    CHUNK_SIZE = 512  # tokens
    CHUNK_OVERLAP = 128  # tokens
    
    # Retrieval parameters
    TOP_K = 5  # Number of chunks to retrieve
    SIMILARITY_THRESHOLD = 0.3
    
    # Generation parameters
    MAX_NEW_TOKENS = 1024
    TEMPERATURE = 0.7
    TOP_P = 0.9
    
    # API configuration
    HOST = "0.0.0.0"
    PORT = 5010
    
    # ClueWeb22 API (optional)
    CLUEWEB22_API_KEY = os.getenv("CLUEWEB22_API_KEY", None)
    CLUEWEB22_API_URL = "https://api.clueweb22.org/search"
    
    CLUEWEB22_FINEWEB_API_KEY = os.getenv("CLUEWEB22_FINEWEB_API_KEY", None)
    CLUEWEB22_FINEWEB_API_URL = "https://clueweb22.us/fineweb/search"
    # Streaming configuration
    STREAM_DELAY = 0.1  # seconds between chunks
    
    @classmethod
    def ensure_dirs(cls):
        """Create necessary directories"""
        cls.DOCS_DIR.mkdir(parents=True, exist_ok=True)
        cls.INDEX_DIR.mkdir(parents=True, exist_ok=True)
