"""
HomeoRAG FastAPI REST API

Serves the RAG pipeline as a REST API with endpoints for:
- Query: Ask questions and get answers
- Health: Check system status
- Stats: Get collection statistics

Usage:
    uvicorn api:app --reload --port 8080
    
Or run directly:
    python api.py

API Docs: http://localhost:8080/docs
"""

import os
import sys
import time
from pathlib import Path
from typing import List, Dict, Optional, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Load environment
load_dotenv()

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import project modules
from src.config import OPENAI_API_KEY, LLM_CONFIG, RETRIEVAL_CONFIG, EMBEDDING_CONFIG
from src.vectorstore.vectorstore import ChromaVectorStore, ChromaConfig
from src.embeddings.embeddings import OpenAIEmbeddingGenerator, EmbeddingConfig
from src.reranking.reranking import CrossEncoderReranker, RerankerConfig
from openai import OpenAI


# =============================================================================
# PYDANTIC MODELS
# =============================================================================

class QueryRequest(BaseModel):
    """Request model for RAG query."""
    question: str = Field(..., description="The question to ask", min_length=3)
    top_k: int = Field(default=5, description="Number of chunks to retrieve", ge=1, le=20)
    use_reranking: bool = Field(default=True, description="Whether to use reranking")
    section_filter: Optional[str] = Field(default=None, description="Filter by section (e.g., MIND, STOMACH)")
    
    class Config:
        json_schema_extra = {
            "example": {
                "question": "What remedies help with anxiety and fear?",
                "top_k": 5,
                "use_reranking": True,
                "section_filter": None
            }
        }


class SourceChunk(BaseModel):
    """A source chunk from retrieval."""
    remedy_name: str
    section: str
    content: str
    similarity_score: float
    rerank_score: Optional[float] = None


class QueryResponse(BaseModel):
    """Response model for RAG query."""
    question: str
    answer: str
    sources: List[SourceChunk]
    model: str
    tokens_used: int
    cost_usd: float
    reranking_used: bool
    timing_ms: Dict[str, float]


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    components: Dict[str, bool]
    collection_count: int
    version: str


class StatsResponse(BaseModel):
    """Collection statistics response."""
    collection_name: str
    total_documents: int
    embedding_model: str
    llm_model: str


# =============================================================================
# GLOBAL STATE
# =============================================================================

class RAGState:
    """Global state for RAG components."""
    vector_store: ChromaVectorStore = None
    embedder: OpenAIEmbeddingGenerator = None
    reranker: CrossEncoderReranker = None
    llm_client: OpenAI = None
    initialized: bool = False


state = RAGState()


# =============================================================================
# LIFESPAN (STARTUP/SHUTDOWN)
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize components on startup, cleanup on shutdown."""
    print("🚀 Starting HomeoRAG API...")
    
    try:
        # Initialize ChromaDB
        print("   📦 Connecting to ChromaDB...")
        chroma_config = ChromaConfig(
            mode="docker",
            host="localhost",
            port=8000,
            collection_name="homeo_remedies"
        )
        state.vector_store = ChromaVectorStore(chroma_config)
        state.vector_store.get_or_create_collection()
        
        # Initialize Embedder
        print("   🔤 Initializing embedder...")
        embedding_config = EmbeddingConfig(model=EMBEDDING_CONFIG["model"])
        state.embedder = OpenAIEmbeddingGenerator(embedding_config)
        
        # Initialize Reranker
        print("   🔄 Loading reranker...")
        reranker_config = RerankerConfig(
            model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
            top_k=5,
            initial_k=15
        )
        state.reranker = CrossEncoderReranker(reranker_config)
        
        # Initialize LLM Client
        print("   🤖 Initializing LLM client...")
        state.llm_client = OpenAI(api_key=OPENAI_API_KEY)
        
        state.initialized = True
        print("✅ HomeoRAG API ready!")
        
    except Exception as e:
        print(f"❌ Startup failed: {e}")
        raise
    
    yield
    
    # Cleanup
    print("👋 Shutting down HomeoRAG API...")


# =============================================================================
# FASTAPI APP
# =============================================================================

app = FastAPI(
    title="HomeoRAG API",
    description="RAG-powered Homeopathy Knowledge Base API using Boericke's Materia Medica",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def build_prompt(question: str, contexts: List[Dict]) -> tuple:
    """Build system and user prompts."""
    system_prompt = """You are a knowledgeable homeopathy assistant specializing in Boericke's Materia Medica.

Answer questions using ONLY the provided context. If the context doesn't contain relevant information, say so.
When mentioning remedies, include their key symptoms. Cite which remedies you reference."""

    context_parts = []
    for i, ctx in enumerate(contexts, 1):
        remedy = ctx.get("metadata", {}).get("remedy_name", "Unknown")
        section = ctx.get("metadata", {}).get("section", "")
        content = ctx.get("document", ctx.get("content", ""))
        context_parts.append(f"[Source {i}: {remedy} - {section}]\n{content}")
    
    context_text = "\n\n---\n\n".join(context_parts)
    
    user_prompt = f"""CONTEXT:
{context_text}

QUESTION: {question}

Provide a comprehensive answer based on the context above."""

    return system_prompt, user_prompt


def calculate_cost(prompt_tokens: int, completion_tokens: int, model: str) -> float:
    """Calculate API cost."""
    pricing = {
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "gpt-4o": {"input": 2.50, "output": 10.00},
    }
    p = pricing.get(model, {"input": 0.0, "output": 0.0})
    return (prompt_tokens / 1_000_000 * p["input"]) + (completion_tokens / 1_000_000 * p["output"])


# =============================================================================
# ENDPOINTS
# =============================================================================

@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API info."""
    return {
        "name": "HomeoRAG API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check health of all components."""
    components = {
        "chromadb": False,
        "embedder": False,
        "reranker": False,
        "llm": False
    }
    collection_count = 0
    
    try:
        if state.vector_store:
            stats = state.vector_store.get_collection_stats()
            collection_count = stats.get("total_documents", 0)
            components["chromadb"] = True
    except:
        pass
    
    components["embedder"] = state.embedder is not None
    components["reranker"] = state.reranker is not None
    components["llm"] = state.llm_client is not None
    
    all_healthy = all(components.values())
    
    return HealthResponse(
        status="healthy" if all_healthy else "degraded",
        components=components,
        collection_count=collection_count,
        version="1.0.0"
    )


@app.get("/stats", response_model=StatsResponse, tags=["Stats"])
async def get_stats():
    """Get collection statistics."""
    if not state.initialized:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    stats = state.vector_store.get_collection_stats()
    
    return StatsResponse(
        collection_name=stats.get("collection_name", "homeo_remedies"),
        total_documents=stats.get("total_documents", 0),
        embedding_model=EMBEDDING_CONFIG["model"],
        llm_model=LLM_CONFIG["model"]
    )


@app.post("/query", response_model=QueryResponse, tags=["Query"])
async def query_rag(request: QueryRequest):
    """
    Query the RAG system.
    
    Send a question and receive an answer grounded in Boericke's Materia Medica.
    """
    if not state.initialized:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    timings = {}
    
    try:
        # Step 1: Retrieve
        start = time.time()
        
        where = None
        if request.section_filter:
            where = {"section": request.section_filter.upper()}
        
        initial_k = 15 if request.use_reranking else request.top_k
        
        results = state.vector_store.search_by_text(
            query_text=request.question,
            embedding_generator=state.embedder,
            n_results=initial_k,
            where=where
        )
        
        timings["retrieval_ms"] = (time.time() - start) * 1000
        
        # Step 2: Rerank (optional)
        if request.use_reranking and state.reranker:
            start = time.time()
            results = state.reranker.rerank(request.question, results, top_k=request.top_k)
            timings["reranking_ms"] = (time.time() - start) * 1000
        else:
            results = results[:request.top_k]
            timings["reranking_ms"] = 0.0
        
        if not results:
            raise HTTPException(status_code=404, detail="No relevant documents found")
        
        # Step 3: Generate
        start = time.time()
        
        system_prompt, user_prompt = build_prompt(request.question, results)
        
        response = state.llm_client.chat.completions.create(
            model=LLM_CONFIG["model"],
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=LLM_CONFIG["temperature"],
            max_tokens=LLM_CONFIG["max_tokens"]
        )
        
        timings["generation_ms"] = (time.time() - start) * 1000
        timings["total_ms"] = timings["retrieval_ms"] + timings["reranking_ms"] + timings["generation_ms"]
        
        # Build response
        answer = response.choices[0].message.content
        usage = response.usage
        cost = calculate_cost(usage.prompt_tokens, usage.completion_tokens, LLM_CONFIG["model"])
        
        sources = []
        for r in results:
            sources.append(SourceChunk(
                remedy_name=r.get("metadata", {}).get("remedy_name", "Unknown"),
                section=r.get("metadata", {}).get("section", ""),
                content=r.get("document", r.get("content", ""))[:500],  # Truncate
                similarity_score=r.get("similarity", r.get("original_score", 0.0)),
                rerank_score=r.get("rerank_score")
            ))
        
        return QueryResponse(
            question=request.question,
            answer=answer,
            sources=sources,
            model=LLM_CONFIG["model"],
            tokens_used=usage.total_tokens,
            cost_usd=cost,
            reranking_used=request.use_reranking,
            timing_ms=timings
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/remedies", tags=["Data"])
async def list_remedies(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0)
):
    """List available remedies in the knowledge base."""
    if not state.initialized:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    # Get sample of remedies
    try:
        sample = state.vector_store.collection.get(
            limit=limit,
            offset=offset,
            include=["metadatas"]
        )
        
        remedies = set()
        for meta in sample.get("metadatas", []):
            if meta and "remedy_name" in meta:
                remedies.add(meta["remedy_name"])
        
        return {
            "remedies": sorted(list(remedies)),
            "count": len(remedies),
            "total_chunks": state.vector_store.collection.count()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    
    print("\n" + "=" * 60)
    print("🏥 HomeoRAG API Server")
    print("=" * 60)
    print("\nStarting server on http://localhost:8080")
    print("API Documentation: http://localhost:8080/docs")
    print("Health Check: http://localhost:8080/health")
    print("\nPress Ctrl+C to stop\n")
    
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8080,
        reload=True
    )