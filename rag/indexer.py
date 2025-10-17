# import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict
from pathlib import Path
import pickle
import logging

logger = logging.getLogger(__name__)

class FAISSIndexer:
    """Create and manage FAISS index for document retrieval"""
    
    def __init__(self, embedding_model_name: str, index_dir: Path):
        self.embedding_model_name = embedding_model_name
        self.index_dir = index_dir
        self.model = None
        self.index = None
        self.chunks = []
        self.dimension = None
        
    def load_model(self):
        """Load embedding model"""
        if self.model is None:
            logger.info(f"Loading embedding model: {self.embedding_model_name}")
            self.model = SentenceTransformer(self.embedding_model_name)
            self.dimension = self.model.get_sentence_embedding_dimension()
            logger.info(f"Embedding dimension: {self.dimension}")
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for texts"""
        self.load_model()
        logger.info(f"Generating embeddings for {len(texts)} texts")
        embeddings = self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        return embeddings
    
    def build_index(self, chunks: List[Dict]) -> None:
        """Build FAISS index from chunks"""
        if not chunks:
            logger.warning("No chunks to index")
            return
        
        self.chunks = chunks
        texts = [chunk["text"] for chunk in chunks]
        
        # Generate embeddings
        embeddings = self.embed_texts(texts)
        
        # Create FAISS index
        self.dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(self.dimension)
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        
        logger.info(f"Built FAISS index with {self.index.ntotal} vectors")
    
    def save_index(self):
        """Save index and chunks to disk"""
        if self.index is None:
            logger.warning("No index to save")
            return
        
        # Save FAISS index
        index_path = self.index_dir / "faiss.index"
        faiss.write_index(self.index, str(index_path))
        
        # Save chunks metadata
        chunks_path = self.index_dir / "chunks.pkl"
        with open(chunks_path, 'wb') as f:
            pickle.dump(self.chunks, f)
        
        logger.info(f"Saved index to {self.index_dir}")
    
    def load_index(self):
        """Load index and chunks from disk"""
        index_path = self.index_dir / "faiss.index"
        chunks_path = self.index_dir / "chunks.pkl"
        
        if not index_path.exists() or not chunks_path.exists():
            logger.warning(f"Index not found at {self.index_dir}")
            return False
        
        # Load FAISS index
        self.index = faiss.read_index(str(index_path))
        
        # Load chunks
        with open(chunks_path, 'rb') as f:
            self.chunks = pickle.load(f)
        
        # Load model for future queries
        self.load_model()
        
        logger.info(f"Loaded index with {self.index.ntotal} vectors")
        return True
