from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional
import logging
import sys
import json

from config import Config
from rag.pipeline import RAGPipeline
from utils.streaming import stream_generator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="MMU-RAGent API",
    description="Text-to-Text RAG System for MMU-RAGent Competition",
    version="1.0.0"
)

# Initialize RAG pipeline
Config.ensure_dirs()
pipeline = RAGPipeline(Config) 
pipeline.generator.load_model()

# Load or build index on startup
@app.on_event("startup")
async def startup_event():
    """Initialize the RAG system on startup"""
    logger.info("Starting up RAG system...")
    
    # Try to load existing index
    # if not pipeline.load_index():
    #     logger.info("No existing index found. Building new index...")
    #     pipeline.index_documents()
    
    logger.info("RAG system ready")

# Request/Response models
class RunRequest(BaseModel):
    question: str
    iid: Optional[str] = None

class EvaluateRequest(BaseModel):
    query: str
    iid: str

class EvaluateResponse(BaseModel):
    query_id: str
    generated_response: str
    citations: list

# Health check endpoint
@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "MMU-RAGent Text-to-Text RAG",
        "version": "1.0.0",
        "indexed": pipeline.is_indexed
    }

@app.get("/health")
async def root():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "MMU-RAGent Text-to-Text RAG",
        "version": "1.0.0",
        "indexed": pipeline.is_indexed
    }

@app.post("/run")
async def run_query(request: RunRequest):
    """
    Streaming endpoint for RAG queries using Server-Sent Events.
    
    Returns streaming responses with:
    - intermediate_steps: reasoning steps (joined with "|||---|||")
    - final_report: the generated answer (streamed)
    - is_intermediate: true for reasoning, false for answer
    - complete: true in final message
    - citations: list of source documents
    """
    try:
        logger.info(f"Received /run request: {request.question[:100]}...")
        
        def api_stream_generator():
            for chunk in pipeline.query_stream_api(request.question):
                yield f"data: {json.dumps(chunk)}\n\n"
        
        return StreamingResponse(
            api_stream_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no"
            }
        )
    
    except Exception as e:
        logger.error(f"Error in /run endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/evaluate", response_model=EvaluateResponse)
async def evaluate_query(request: EvaluateRequest):
    """
    Non-streaming endpoint for evaluation.
    Returns complete answer with citations.
    """
    try:
        logger.info(f"Received /evaluate request: {request.query[:100]}...")
        
        # Execute query using API
        answer, chunks, _ = pipeline.query_api(request.query)
        
        # Format citations
        citations = []
        for chunk in chunks:
            citations.append({
                "source": chunk.get("url", "Unknown"),
                "chunk_id": chunk.get("id", ""),
                "score": float(chunk.get("similarity_score", 0.0)),
                "text": chunk.get("text", "")[:200] + "..."  # First 200 chars
            })
        
        return EvaluateResponse(
            query_id=request.iid,
            generated_response=answer,
            citations=citations
        )
    
    except Exception as e:
        logger.error(f"Error in /evaluate endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/reindex")
async def reindex_documents():
    """
    Manually trigger re-indexing of documents.
    Useful for updating the index with new documents.
    """
    try:
        logger.info("Manual reindex triggered")
        pipeline.index_documents()
        return {"status": "success", "message": "Documents reindexed successfully"}
    except Exception as e:
        logger.error(f"Error during reindexing: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=Config.HOST, port=Config.PORT)
    