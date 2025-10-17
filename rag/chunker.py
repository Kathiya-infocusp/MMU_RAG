from typing import Dict, List
from .tokenizer import Tokenizer
import logging

logger = logging.getLogger(__name__)

class DocumentChunker:
    """Chunk documents into smaller pieces with overlap"""
    
    def __init__(self, tokenizer: Tokenizer, chunk_size: int = 512, overlap: int = 128):
        self.tokenizer = tokenizer
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def chunk_text(self, text: str) -> List[str]:
        """Chunk text with token-based overlap"""
        if not text:
            return []
        
        tokens = self.tokenizer.encode(text)
        chunks = []
        
        if len(tokens) <= self.chunk_size:
            # Text is smaller than chunk size, return as is
            return [text]
        
        start = 0
        while start < len(tokens):
            end = min(start + self.chunk_size, len(tokens))
            chunk_tokens = tokens[start:end]
            chunk_text = self.tokenizer.decode(chunk_tokens)
            chunks.append(chunk_text)
            
            # Move start position with overlap
            if end == len(tokens):
                break
            start = end - self.overlap
        
        return chunks
    
    def chunk_document(self, document: Dict) -> List[Dict]:
        """Chunk a document and maintain metadata"""
        text = document.get("text", "")
        if not text:
            return []
        
        chunks_text = self.chunk_text(text)
        chunked_docs = []
        
        for i, chunk in enumerate(chunks_text):
            chunked_doc = {
                "text": chunk,
                "chunk_id": f"{document.get('id', 'unknown')}_{i}",
                "parent_id": document.get('id', 'unknown'),
                "chunk_index": i,
                "title": document.get("title", ""),
            }
            # Copy other metadata
            for key, value in document.items():
                if key not in ["text", "id", "title"]:
                    chunked_doc[key] = value
            
            chunked_docs.append(chunked_doc)
        
        return chunked_docs
    
    def chunk_documents(self, documents: List[Dict]) -> List[Dict]:
        """Chunk multiple documents"""
        all_chunks = []
        
        for doc in documents:
            try:
                chunks = self.chunk_document(doc)
                all_chunks.extend(chunks)
            except Exception as e:
                logger.error(f"Error chunking document {doc.get('id', 'unknown')}: {e}")
        
        logger.info(f"Created {len(all_chunks)} chunks from {len(documents)} documents")
        return all_chunks
