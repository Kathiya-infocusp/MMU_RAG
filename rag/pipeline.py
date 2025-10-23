from pathlib import Path
from typing import List, Dict, Generator, Tuple
import logging

from .loader import DocumentLoader
from .cleaner import TextCleaner
from .tokenizer import Tokenizer
from .chunker import DocumentChunker
from .indexer import FAISSIndexer
from .retriever import Retriever
from .generator import AnswerGenerator

logger = logging.getLogger(__name__)

class RAGPipeline:
    """Main RAG pipeline orchestrating all components"""
    
    def __init__(self, config):
        self.config = config
        
        # Initialize components
        self.loader = DocumentLoader(config.DOCS_DIR)
        self.cleaner = TextCleaner()
        self.tokenizer = Tokenizer()
        self.chunker = DocumentChunker(self.tokenizer, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        self.indexer = FAISSIndexer(config.EMBEDDING_MODEL, config.INDEX_DIR)
        self.retriever = Retriever(self.indexer, config.TOP_K, config.SIMILARITY_THRESHOLD)
        self.generator = AnswerGenerator(config.GENERATOR_MODEL, config.USE_8BIT, config.USE_4BIT)
        
        self.is_indexed = False
    
    def index_documents(self, documents: List[Dict] = None) -> None:
        """Build the complete index from documents"""
        logger.info("Starting document indexing pipeline")
        
        # Load documents if not provided
        if documents is None:
            documents = self.loader.load_all()
        
        if not documents:
            logger.warning("No documents to index")
            return
        
        # Clean documents
        logger.info("Cleaning documents...")
        cleaned_docs = self.cleaner.clean_documents(documents)
        
        # Chunk documents
        logger.info("Chunking documents...")
        chunks = self.chunker.chunk_documents(cleaned_docs)
        
        # Build index
        logger.info("Building FAISS index...")
        self.indexer.build_index(chunks)
        
        # Save index
        logger.info("Saving index...")
        self.indexer.save_index()
        
        self.is_indexed = True
        logger.info("Indexing complete")
    
    def load_index(self) -> bool:
        """Load existing index"""
        logger.info("Loading existing index...")
        success = self.indexer.load_index()
        if success:
            self.is_indexed = True
            logger.info("Index loaded successfully")
        return success
    
    def query(self, query: str) -> Tuple[str, List[Dict], List[str]]:
        """Execute a query through the RAG pipeline"""
        if not self.is_indexed:
            if not self.load_index():
                logger.error("No index available. Please index documents first.")
                return "Error: No documents indexed.", [], []
        
        # Retrieve relevant chunks
        logger.info(f"Processing query: {query[:100]}...")
        chunks = self.retriever.retrieve(query)
        
        if not chunks:
            logger.warning("No relevant chunks found")
            return "I couldn't find relevant information to answer your question.", [], []
        
        # Format context
        context = self.retriever.format_context(chunks)
        
        # Generate intermediate steps for streaming
        intermediate_steps = [
            f"Retrieved {len(chunks)} relevant document chunks",
            f"Found information from sources: {', '.join(set(c.get('title', 'Unknown') for c in chunks))}",
            "Analyzing retrieved context and generating answer..."
        ]
        
        # Generate answer
        logger.info("Generating answer...")
        answer = self.generator.generate(
            query, 
            context,
            max_new_tokens=self.config.MAX_NEW_TOKENS,
            temperature=self.config.TEMPERATURE,
            top_p=self.config.TOP_P
        )
        
        return answer, chunks, intermediate_steps
    
    def query_api(self, query: str) -> Tuple[str, List[Dict], List[str]]:
        """Execute a query using API retrieval (no indexing required)"""
        # Retrieve relevant chunks from API
        logger.info(f"Processing API query: {query[:100]}...")
        chunks = self.retriever.retrieve_from_api(query,max_total_tokens=self.config.MAX_NEW_TOKENS)
        
        if not chunks:
            logger.warning("No relevant chunks found from API")
            return "I couldn't find relevant information to answer your question.", [], []
        
        # Format context
        context = self.retriever.format_context(chunks)
        
        # Generate intermediate steps
        intermediate_steps = [
            f"Retrieved {len(chunks)} relevant documents from web search",
            f"Found information from sources: {', '.join(set(c.get('url', 'Unknown') for c in chunks))}",
            "Analyzing retrieved context and generating answer..."
        ]
        
        # Generate answer
        logger.info("Generating answer...")
        answer = self.generator.generate(
            query, 
            context,
            max_new_tokens=self.config.MAX_NEW_TOKENS,
            temperature=self.config.TEMPERATURE,
            top_p=self.config.TOP_P
        )
        
        return answer, chunks, intermediate_steps
    
    def query_stream_api(self, query: str) -> Generator[Dict, None, None]:
        """Execute query with streaming response using API retrieval"""
        # Retrieve relevant chunks from API
        logger.info(f"Processing streaming API query: {query[:100]}...")
        chunks = self.retriever.retrieve_from_api(query,max_total_tokens=self.config.MAX_NEW_TOKENS)
        
        # Prepare citations as array of URLs
        citations = [chunk.get("url", "Unknown") for chunk in chunks]
        
        # Stream intermediate steps
        intermediate_steps = [
            f"Searching web for relevant information",
            f"Retrieved {len(chunks)} relevant documents",
            f"Sources: {', '.join(set(c.get('url', 'Unknown')[:50] for c in chunks[:3]))}",
            "Analyzing context and formulating response"
        ]
        
        # Yield intermediate steps
        combined_steps = "|||---|||".join(intermediate_steps)
        yield {
            "intermediate_steps": combined_steps,
            "final_report": None,
            "is_intermediate": True,
            "complete": False
        }
        
        if not chunks:
            yield {
                "intermediate_steps": None,
                "final_report": "I couldn't find relevant information to answer your question.",
                "is_intermediate": False,
                "complete": True,
                "citations": citations
            }
            return
        
        # Format context
        context = self.retriever.format_context(chunks)
        
        # Stream answer generation
        think_tag=False
        accumulated_answer = ""
        for chunk_text in self.generator.generate_stream(
            query, 
            context,
            max_new_tokens=self.config.MAX_NEW_TOKENS,
            temperature=self.config.TEMPERATURE,
            top_p=self.config.TOP_P
        ):
            accumulated_answer += chunk_text


            if "</think>" in chunk_text: 
                think_tag=True
                chunk_text = chunk_text.split('</think>')[-1]

            if think_tag:
                # pre_think,post_think = accumulated_answer.split('</think>',1) 
                pre_think = ""
                post_think = chunk_text
            else:
                pre_think = chunk_text#accumulated_answer
                post_think = ""

            yield {
                "intermediate_steps": pre_think,
                "final_report": post_think,
                "is_intermediate": False,
                "complete": False,
                "citations": citations
            }
        
        if think_tag:
            post_think = accumulated_answer.split('</think>')[-1]
        else:
            # pre_think = accumulated_answer
            post_think = ""
        # Final message with complete flag

        yield {
            "intermediate_steps": None,
            "final_report": post_think,
            "is_intermediate": False,
            "complete": True,
            "citations": citations
        }
    
    def query_stream(self, query: str) -> Generator[Dict, None, None]:
        """Execute query with streaming response"""
        if not self.is_indexed:
            if not self.load_index():
                yield {
                    "intermediate_steps": None,
                    "final_report": "Error: No documents indexed.",
                    "is_intermediate": False,
                    "complete": True,
                    "citations": []
                }
                return
        
        # Retrieve relevant chunks
        logger.info(f"Processing streaming query: {query[:100]}...")
        chunks = self.retriever.retrieve(query)
        
        # Prepare citations as array of URLs/sources
        citations = [chunk.get("title", "Unknown") for chunk in chunks]
        
        # Stream intermediate steps
        intermediate_steps = [
            f"Searching document collection for relevant information",
            f"Retrieved {len(chunks)} relevant passages",
            f"Sources: {', '.join(set(c.get('title', 'Unknown') for c in chunks[:3]))}",
            "Analyzing context and formulating response"
        ]
        
        # Yield intermediate steps
        combined_steps = "\n|||---|||\n".join(intermediate_steps)
        yield {
            "intermediate_steps": combined_steps,
            "final_report": None,
            "is_intermediate": True,
            "complete": False
        }
        
        if not chunks:
            yield {
                "intermediate_steps": None,
                "final_report": "I couldn't find relevant information to answer your question.",
                "is_intermediate": False,
                "complete": True,
                "citations": citations
            }
            return
        
        # Format context
        context = self.retriever.format_context(chunks)
        
        # Stream answer generation
        think_tag_processed = False
        accumulated_answer = ""
        intermediate_steps = ""
        
        for chunk_text in self.generator.generate_stream(
            query, 
            context,
            max_new_tokens=self.config.MAX_NEW_TOKENS,
            temperature=self.config.TEMPERATURE,
            top_p=self.config.TOP_P
        ):
            
            if not think_tag_processed and "</think>" in chunk_text:
                # Split at </think>
                pre_think, post_think = chunk_text.split("</think>", 1)
                
                # Save intermediate steps
                intermediate_steps += pre_think.strip()
                
                # Yield intermediate thinking response
                yield {
                    "intermediate_steps": intermediate_steps.replace("\n", "\n|||---|||\n"),
                    "final_report": None,
                    "is_intermediate": True,
                    "complete": False,
                    "citations": citations
                }
                
                # Start accumulating final answer after </think>
                accumulated_answer += post_think
                think_tag_processed = True
                continue  # Skip to next chunk to avoid double-yielding

            # After </think> is already processed, just accumulate final answer
            if think_tag_processed:
                accumulated_answer += chunk_text
                yield {
                    "intermediate_steps": None,
                    "final_report": accumulated_answer,
                    "is_intermediate": False,
                    "complete": False,
                    "citations": citations
                }
        
        # Final message with complete flag
        yield {
            "intermediate_steps": None,
            "final_report": accumulated_answer,
            "is_intermediate": False,
            "complete": True,
            "citations": citations
        }