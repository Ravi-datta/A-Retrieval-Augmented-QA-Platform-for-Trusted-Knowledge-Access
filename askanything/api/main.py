"""FastAPI server for the AskAnything QA system."""

import os
import logging
from typing import Optional, List, Dict, Any
from pathlib import Path

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import structlog

from ..ingest.ingester import DocumentIngester
from ..ingest.indexer import Indexer
from ..ingest.embedder import Embedder
from ..qa.retriever import Retriever
from ..qa.reader import Reader
from ..qa.generator import Generator
from ..qa.qa_system import QASystem, QAAnswer

# Configure structured logging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
        structlog.processors.JSONRenderer()
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    wrapper_class=structlog.stdlib.BoundLogger,
    cache_logger_on_first_use=True,
)

logger = structlog.get_logger()

# Pydantic models for API requests/responses
class AskRequest(BaseModel):
    question: str = Field(..., description="The question to answer")
    max_sources: int = Field(5, description="Maximum number of sources to include")
    confidence_threshold: Optional[float] = Field(None, description="Minimum confidence threshold")
    answer_type: Optional[str] = Field(None, description="Preferred answer type ('extractive' or 'generative')")

class SourceResponse(BaseModel):
    content: str
    metadata: Dict[str, Any]
    score: float

class AskResponse(BaseModel):
    answer: str
    confidence: float
    sources: List[SourceResponse]
    answer_type: str
    retrieval_time_ms: float
    qa_time_ms: float
    model_info: Dict[str, Any]

class HealthResponse(BaseModel):
    status: str
    system_info: Dict[str, Any]

class IngestRequest(BaseModel):
    input_path: str = Field(..., description="Path to documents to ingest")
    chunk_size: int = Field(512, description="Chunk size in tokens")
    overlap: int = Field(50, description="Overlap between chunks")
    embedding_model: str = Field("all-MiniLM-L6-v2", description="Embedding model to use")

class IngestResponse(BaseModel):
    status: str
    documents_processed: int
    documents_failed: int
    total_chunks: int
    output_path: str

# Global QA system instance
qa_system: Optional[QASystem] = None

# Create FastAPI app
app = FastAPI(
    title="AskAnything API",
    description="Retrieval-augmented question answering system",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def create_qa_system(
    index_path: str,
    embedding_model: str = "all-MiniLM-L6-v2",
    qa_model: str = "deepset/roberta-base-squad2",
    generation_model: str = "google/flan-t5-small",
    use_gpu: bool = False
) -> QASystem:
    """Create and initialize the QA system."""
    global qa_system
    
    logger.info("Initializing QA system", index_path=index_path)
    
    try:
        # Load index
        embedder = Embedder(model_name=embedding_model, use_gpu=use_gpu)
        embedding_dim = embedder.get_embedding_dimension()
        
        indexer = Indexer(embedding_dim=embedding_dim)
        indexer.load(index_path)
        
        # Create retriever
        retriever = Retriever(
            indexer=indexer,
            embedder=embedder,
            k=5,
            score_threshold=0.5
        )
        
        # Create reader
        reader = Reader(
            model_name=qa_model,
            device="cuda" if use_gpu else "cpu"
        )
        
        # Create generator (optional)
        generator = None
        try:
            generator = Generator(
                model_name=generation_model,
                device="cuda" if use_gpu else "cpu"
            )
        except Exception as e:
            logger.warning("Failed to load generation model", error=str(e))
        
        # Create QA system
        qa_system = QASystem(
            retriever=retriever,
            reader=reader,
            generator=generator,
            use_extractive=True,
            use_generative=generator is not None
        )
        
        logger.info("QA system initialized successfully")
        return qa_system
        
    except Exception as e:
        logger.error("Failed to initialize QA system", error=str(e))
        raise

def get_qa_system() -> QASystem:
    """Dependency to get the QA system instance."""
    if qa_system is None:
        raise HTTPException(status_code=503, detail="QA system not initialized")
    return qa_system

@app.on_event("startup")
async def startup_event():
    """Initialize the QA system on startup."""
    global qa_system
    
    # Check if index path is provided
    index_path = os.getenv("INDEX_PATH")
    if index_path and Path(index_path).exists():
        try:
            qa_system = create_qa_system(
                index_path=index_path,
                embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
                qa_model=os.getenv("QA_MODEL", "deepset/roberta-base-squad2"),
                generation_model=os.getenv("GENERATION_MODEL", "google/flan-t5-small"),
                use_gpu=os.getenv("USE_GPU", "false").lower() == "true"
            )
        except Exception as e:
            logger.error("Failed to initialize QA system on startup", error=str(e))

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint."""
    return {"message": "AskAnything API", "version": "1.0.0"}

@app.get("/health", response_model=HealthResponse)
async def health_check(qa_system: QASystem = Depends(get_qa_system)):
    """Health check endpoint."""
    try:
        system_info = qa_system.get_system_info()
        return HealthResponse(
            status="healthy",
            system_info=system_info
        )
    except Exception as e:
        logger.error("Health check failed", error=str(e))
        raise HTTPException(status_code=503, detail="System unhealthy")

@app.post("/ask", response_model=AskResponse)
async def ask_question(
    request: AskRequest,
    qa_system: QASystem = Depends(get_qa_system)
):
    """Ask a question and get an answer."""
    try:
        logger.info("Processing question", question=request.question[:100])
        
        # Get answer from QA system
        answer = qa_system.ask(
            question=request.question,
            max_sources=request.max_sources,
            confidence_threshold=request.confidence_threshold,
            answer_type=request.answer_type
        )
        
        if not answer:
            raise HTTPException(status_code=404, detail="No answer found")
        
        # Convert sources to response format
        sources = [
            SourceResponse(
                content=source.content,
                metadata=source.metadata,
                score=source.score
            )
            for source in answer.sources
        ]
        
        response = AskResponse(
            answer=answer.answer,
            confidence=answer.confidence,
            sources=sources,
            answer_type=answer.answer_type,
            retrieval_time_ms=answer.retrieval_time_ms,
            qa_time_ms=answer.qa_time_ms,
            model_info=answer.model_info
        )
        
        logger.info("Question answered successfully", 
                   confidence=answer.confidence,
                   answer_type=answer.answer_type)
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error processing question", error=str(e))
        raise HTTPException(status_code=500, detail="Internal server error")

@app.post("/ingest", response_model=IngestResponse)
async def ingest_documents(request: IngestRequest):
    """Ingest documents into the system."""
    try:
        logger.info("Starting document ingestion", input_path=request.input_path)
        
        # Create ingester
        ingester = DocumentIngester(
            chunk_size=request.chunk_size,
            overlap=request.overlap,
            embedding_model=request.embedding_model
        )
        
        # Determine output path
        output_path = os.getenv("INDEX_PATH", "index")
        
        # Ingest documents
        stats = ingester.ingest(
            input_path=request.input_path,
            output_path=output_path
        )
        
        if stats['status'] != 'success':
            raise HTTPException(status_code=400, detail=f"Ingestion failed: {stats['status']}")
        
        # Reload QA system with new index
        global qa_system
        if qa_system is not None:
            qa_system = create_qa_system(
                index_path=output_path,
                embedding_model=request.embedding_model
            )
        
        response = IngestResponse(
            status=stats['status'],
            documents_processed=stats['documents_processed'],
            documents_failed=stats['documents_failed'],
            total_chunks=stats['total_chunks'],
            output_path=stats['output_path']
        )
        
        logger.info("Document ingestion completed", stats=stats)
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error during ingestion", error=str(e))
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/stats")
async def get_stats(qa_system: QASystem = Depends(get_qa_system)):
    """Get system statistics."""
    try:
        stats = qa_system.get_system_info()
        return stats
    except Exception as e:
        logger.error("Error getting stats", error=str(e))
        raise HTTPException(status_code=500, detail="Internal server error")

if __name__ == "__main__":
    import uvicorn
    
    # Get configuration from environment
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    log_level = os.getenv("LOG_LEVEL", "info")
    
    logger.info("Starting AskAnything API server", host=host, port=port)
    
    uvicorn.run(
        "askanything.api.main:app",
        host=host,
        port=port,
        log_level=log_level,
        reload=False
    )
