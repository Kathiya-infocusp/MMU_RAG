import numpy as np
# import faiss
from typing import List, Dict, Tuple
# from .indexer import FAISSIndexer
import nltk
from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer
import logging
import requests
import base64
import json
import os 
from dotenv import load_dotenv
load_dotenv()

logger = logging.getLogger(__name__)
nltk.download("punkt")

# Initialize models
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", use_fast=True)
# tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0", use_fast=True)

def smart_truncate_text(text, query, max_tokens, top_k=5):
    sentences = nltk.sent_tokenize(text)

    # Compute embeddings
    sentence_embeddings = embed_model.encode(sentences, convert_to_tensor=True)
    query_embedding = embed_model.encode(query, convert_to_tensor=True)

    # Compute cosine similarity
    similarities = util.cos_sim(query_embedding, sentence_embeddings).squeeze(0)

    # Pair sentences with similarity scores
    scored_sentences = list(zip(sentences, similarities.tolist()))

    # Sort by relevance
    scored_sentences = sorted(scored_sentences, key=lambda x: x[1], reverse=True)

    selected_sentences = []
    token_count = 0

    for sentence, score in scored_sentences:
        sentence_tokens = tokenizer.encode(sentence, add_special_tokens=False)
        if token_count + len(sentence_tokens) > max_tokens:
            continue
        selected_sentences.append(sentence)
        token_count += len(sentence_tokens)

        if token_count >= max_tokens:
            break

    return " ".join(selected_sentences)

def allocate_context_tokens_dynamic(parsed_results, query, max_total_tokens=2000):
    """
    Dynamically allocate context tokens across parsed documents based on remaining budget.
    Returns a new list of documents with 'final_context' and 'used_tokens'.
    """
    # Compute token length for each document
    doc_infos = []
    for i, doc in enumerate(parsed_results):
        content = doc.get("text", "")
        token_len = len(tokenizer.encode(content, add_special_tokens=False))
        doc_infos.append({
            "index": i,  # original order
            "content": content,
            "token_len": token_len
        })

    # Sort docs by token length (ascending) so small docs are processed first
    doc_infos.sort(key=lambda x: x["token_len"])

    total_docs = len(doc_infos)
    remaining_tokens = max_total_tokens
    unprocessed_docs = total_docs

    # Output list preserving original order
    final_docs = [None] * total_docs

    for doc in doc_infos:
        idx = doc["index"]
        content = doc["content"]
        token_len = doc["token_len"]

        # Dynamically compute per-doc limit
        if unprocessed_docs > 0:
            per_doc_token_limit = remaining_tokens // unprocessed_docs
        else:
            per_doc_token_limit = 0

        if token_len <= per_doc_token_limit:
            # Use full content
            final_docs[idx] = {
                **parsed_results[idx],
                "final_context": content,
                "used_tokens": token_len,
                "truncated": False
            }
            used = token_len
        elif remaining_tokens > 0:
            # Truncate content to fit
            truncated = smart_truncate_text(content, query, max_tokens=per_doc_token_limit)
            actual_token_len = len(tokenizer.encode(truncated, add_special_tokens=False))
            final_docs[idx] = {
                **parsed_results[idx],
                "final_context": truncated,
                "used_tokens": actual_token_len,
                "truncated": True
            }
            used = actual_token_len
        else:
            # No tokens left
            final_docs[idx] = {
                **parsed_results[idx],
                "final_context": "",
                "used_tokens": 0,
                "truncated": True
            }
            used = 0

        remaining_tokens -= used
        unprocessed_docs -= 1

    return final_docs

class Retriever:
    """Retrieve relevant chunks for a query"""
    
    def __init__(self, indexer, top_k: int = 5, threshold: float = 0.3):
        # self.indexer = indexer
        self.top_k = top_k
        self.threshold = threshold
    
    def retrieve(self, query: str) -> List[Dict]:
        """Retrieve relevant chunks for query"""
        if self.indexer.index is None or not self.indexer.chunks:
            logger.warning("Index not loaded")
            return []
        
        # Embed query
        query_embedding = self.indexer.embed_texts([query])
        faiss.normalize_L2(query_embedding)
        
        # Search index
        distances, indices = self.indexer.index.search(query_embedding, self.top_k)
        
        # Convert L2 distances to cosine similarity scores
        # For normalized vectors: cosine_sim = 1 - (L2_dist^2 / 2)
        similarities = 1 - (distances[0] ** 2) / 2
        
        # Filter by threshold and collect results
        results = []
        for idx, score in zip(indices[0], similarities):
            if idx < len(self.indexer.chunks) and score >= self.threshold:
                chunk = self.indexer.chunks[idx].copy()
                chunk["similarity_score"] = float(score)
                results.append(chunk)
        
        logger.info(f"Retrieved {len(results)} chunks for query")
        return results
    
    def retrieve_from_api(self, query: str, num_docs: int = None, max_total_tokens: int = 2000) -> List[Dict]:
        """Retrieve content from ClueWeb22 FineWeb API"""
        if num_docs is None:
            num_docs = self.top_k
            
        request_url = f"https://clueweb22.us/fineweb/search?query={query}&k={num_docs}"
        headers = {
            "X-API-Key": os.getenv("CLUEWEB22_FINEWEB_API_KEY", None) 
        }
        
        try:
            response = requests.get(request_url, headers=headers)
            
            if response.status_code != 200:
                logger.error(f"API error: {response.status_code}")
                return []
            
            json_data = response.json()
            results = json_data.get("results", [])
            
            parsed_results = []
            for i, returned_document in enumerate(results):
                try:
                    decoded_result = base64.b64decode(returned_document).decode("utf-8")
                    parsed_result = json.loads(decoded_result)
                    
                    # Format as chunk with similarity score
                    chunk = {
                        "id": parsed_result.get("id", f"api_{i}"),
                        "text": parsed_result.get("text", ""),
                        "title": parsed_result.get("url", "Web Document"),
                        "source": "api",
                        "url": parsed_result.get("url", ""),
                        "date": parsed_result.get("date", ""),
                        "language": parsed_result.get("language", "en"),
                        "similarity_score": 1.0 - (i * 0.1)  # Decreasing score by rank
                    }
                    parsed_results.append(chunk)
                except Exception as e:
                    logger.warning(f"Failed to parse API result {i}: {e}")
                    continue
            
            logger.info(f"Retrieved {len(parsed_results)} chunks from API")
            final_docs = allocate_context_tokens_dynamic(parsed_results, query,max_total_tokens)
            return final_docs
            
        except Exception as e:
            logger.error(f"API retrieval failed: {e}")
            return []
    
    def retrieve_with_metadata(self, query: str) -> Tuple[List[Dict], List[str]]:
        """Retrieve chunks and return both chunks and context strings"""
        chunks = self.retrieve(query)
        
        # Format context strings
        contexts = []
        for i, chunk in enumerate(chunks):
            context = f"[Document {i+1}] {chunk.get('title', 'Untitled')}\n{chunk['text']}"
            contexts.append(context)
        
        return chunks, contexts
    
    def format_context(self, chunks: List[Dict]) -> str:
        """Format retrieved chunks into a single context string"""
        if not chunks:
            return ""
        
        context_parts = []
        for i, chunk in enumerate(chunks):
            title = chunk.get('title', 'Untitled')
            text = chunk['final_context']
            score = chunk.get('similarity_score', 0.0)
            
            context_parts.append(
                f"[Source {i+1}] {title} (relevance: {score:.2f})\n{text}\n"
            )
        
        return "\n".join(context_parts)
