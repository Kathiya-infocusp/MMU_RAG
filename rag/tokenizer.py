from transformers import AutoTokenizer
from typing import List
import logging

logger = logging.getLogger(__name__)

class Tokenizer:
    """Tokenization utilities for chunking and processing"""
    
    def __init__(self, model_name: str = "bert-base-uncased"):
        """Initialize tokenizer with a base model"""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            logger.info(f"Loaded tokenizer: {model_name}")
        except Exception as e:
            logger.warning(f"Failed to load {model_name}, falling back to default: {e}")
            self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    
    def encode(self, text: str) -> List[int]:
        """Encode text to token ids"""
        return self.tokenizer.encode(text, add_special_tokens=False)
    
    def decode(self, token_ids: List[int]) -> str:
        """Decode token ids back to text"""
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)
    
    def count_tokens(self, text: str) -> int:
        """Count number of tokens in text"""
        return len(self.encode(text))
    
    def split_by_tokens(self, text: str, max_tokens: int) -> List[str]:
        """Split text into chunks by token count"""
        tokens = self.encode(text)
        chunks = []
        
        for i in range(0, len(tokens), max_tokens):
            chunk_tokens = tokens[i:i + max_tokens]
            chunk_text = self.decode(chunk_tokens)
            chunks.append(chunk_text)
        
        return chunks
    
    def get_overlap_tokens(self, text: str, start_idx: int, end_idx: int) -> str:
        """Extract a specific token range from text"""
        tokens = self.encode(text)
        overlap_tokens = tokens[start_idx:end_idx]
        return self.decode(overlap_tokens)
