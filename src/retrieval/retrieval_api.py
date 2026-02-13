"""
Retrieval API for HomeoRAG

FastAPI-based REST API for semantic search and remedy retrieval.

Endpoints:
    GET  /health              - Health check
    POST /search              - Basic semantic search
    POST /search/rerank       - Search with reranking
    POST /search/hybrid       - Hybrid search (vector + rerank)
    GET  /remedies/{id}       - Get remedy by ID
    GET  /stats               - Collection statistics

Author: HomeoRAG Team
"""

import os
from typing import List, Dict, Optional, Any
from dataclasses import dataclass
from enum import Enum
import time

# FastAPI
try:
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, Field
    import uvicorn
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False
    print("⚠️ FastAPI not installed. Run: uv add fastapi uvicorn")

# Load environment
from dotenv import load_dotenv
load_dotenv()


# =============================================================================
# PYDANTIC MODELS
# =============================================================================

class SearchRequest(BaseModel):
    """Search request body."""
    query: str = Field(..., description="Search query text", min_length=1)
    top_k: int = Field(default=10, description="Number of results", ge=1, le=50)
    section_filter: Optional[str] = Field(default=None, description="Filter by section (e.g., STOMACH)")
    remedy_filter: Optional[str] = Field(default=None, description="Filter by remedy ID")


class SearchResult(BaseModel):
    """Single search result."""
    chunk_id: str
    remedy_id: str
    remedy_name: str
    section: str
    text: str
    similarity: float
    rerank_score: Optional[float] = None
    hybrid_score: Optional[float] = None
    rank: int


class SearchResponse(BaseModel):
    """Search response."""
    query: str
    total_results: int
    search_time_ms: float
    reranking_applied: bool
    results: List[SearchResult]


class RemedyInfo(BaseModel):
    """Remedy information."""
    id: str
    name: str
    synonyms: List[str]
    sections: Dict[str, str]
    chunk_count: int


class StatsResponse(BaseModel):
    """Statistics response."""
    total_remedies: int
    total_chunks: int
    collection_name: str
    embedding_model: str
    reranker_model: Optional[str]


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    chromadb: str
    openai: str
    reranker: str


# =============================================================================
# RETRIEVAL SERVICE
# =============================================================================

class RetrievalService:
    """
    Core retrieval service that handles search operations.
    """
    
    def __init__(self, 
                 enable_reranker: bool = True,
                 reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """
        Initialize the retrieval service.
        
        Args:
            enable_reranker: Whether to load reranker model
            reranker_model: Which reranker model to use
        """
        self.vector_store = None
        self.embedding_generator = None
        self.reranker = None
        self.hybrid_reranker = None
        self.reranker_model = reranker_model
        
        self._initialize_components(enable_reranker)
    
    def _initialize_components(self, enable_reranker: bool) -> None:
        """Initialize all components."""
        
        # Initialize vector store
        print("🔄 Initializing retrieval service...")
        
        from src.vectorstore.vectorstore import ChromaVectorStore, ChromaConfig
        from src.embeddings.embeddings import OpenAIEmbeddingGenerator, EmbeddingConfig
        
        # ChromaDB
        chroma_config = ChromaConfig(
            mode="docker",
            host="localhost",
            port=8000,
            collection_name="homeo_remedies"
        )
        self.vector_store = ChromaVectorStore(chroma_config)
        self.vector_store.get_or_create_collection()
        
        # OpenAI Embeddings
        embedding_config = EmbeddingConfig(model="text-embedding-3-small")
        self.embedding_generator = OpenAIEmbeddingGenerator(embedding_config)
        
        # Reranker (optional)
        if enable_reranker:
            try:
                from src.retrieval.reranker import CrossEncoderReranker, HybridReranker, RerankerConfig
                
                reranker_config = RerankerConfig(model_name=self.reranker_model)
                self.reranker = CrossEncoderReranker(reranker_config)
                self.hybrid_reranker = HybridReranker(
                    cross_encoder_config=reranker_config,
                    vector_weight=0.3,
                    rerank_weight=0.7
                )
                print("✅ Reranker initialized")
            except Exception as e:
                print(f"⚠️ Reranker not available: {e}")
        
        print("✅ Retrieval service ready")
    
    def search(self,
               query: str,
               top_k: int = 10,
               section_filter: Optional[str] = None,
               remedy_filter: Optional[str] = None) -> List[Dict]:
        """
        Basic semantic search.
        
        Args:
            query: Search query
            top_k: Number of results
            section_filter: Filter by section
            remedy_filter: Filter by remedy ID
            
        Returns:
            List of search results
        """
        # Build metadata filter
        where = None
        if section_filter or remedy_filter:
            where = {}
            if section_filter:
                where["section"] = section_filter.upper()
            if remedy_filter:
                where["remedy_id"] = remedy_filter
        
        # Search
        results = self.vector_store.search_by_text(
            query_text=query,
            embedding_generator=self.embedding_generator,
            n_results=top_k,
            where=where
        )
        
        return results
    
    def search_with_rerank(self,
                           query: str,
                           top_k: int = 10,
                           initial_k: int = 50,
                           section_filter: Optional[str] = None) -> List[Dict]:
        """
        Search with cross-encoder reranking.
        
        Args:
            query: Search query
            top_k: Final number of results
            initial_k: Initial retrieval count (before reranking)
            section_filter: Filter by section
            
        Returns:
            Reranked search results
        """
        if not self.reranker:
            raise RuntimeError("Reranker not available")
        
        # Initial retrieval (get more than needed)
        initial_results = self.search(
            query=query,
            top_k=initial_k,
            section_filter=section_filter
        )
        
        if not initial_results:
            return []
        
        # Rerank
        reranked = self.reranker.rerank_results(
            query=query,
            results=initial_results,
            text_key="document",
            top_k=top_k
        )
        
        return reranked
    
    def search_hybrid(self,
                      query: str,
                      top_k: int = 10,
                      initial_k: int = 50,
                      section_filter: Optional[str] = None) -> List[Dict]:
        """
        Hybrid search combining vector similarity and reranking.
        
        Args:
            query: Search query
            top_k: Final number of results
            initial_k: Initial retrieval count
            section_filter: Filter by section
            
        Returns:
            Hybrid-scored search results
        """
        if not self.hybrid_reranker:
            raise RuntimeError("Hybrid reranker not available")
        
        # Initial retrieval
        initial_results = self.search(
            query=query,
            top_k=initial_k,
            section_filter=section_filter
        )
        
        if not initial_results:
            return []
        
        # Hybrid rerank
        hybrid_results = self.hybrid_reranker.rerank(
            query=query,
            results=initial_results,
            top_k=top_k
        )
        
        return hybrid_results
    
    def get_stats(self) -> Dict:
        """Get collection statistics."""
        stats = self.vector_store.get_collection_stats()
        stats["embedding_model"] = "text-embedding-3-small"
        stats["reranker_model"] = self.reranker_model if self.reranker else None
        return stats


# =============================================================================
# FASTAPI APPLICATION
# =============================================================================

def create_app(enable_reranker: bool = True) -> FastAPI:
    """Create and configure the FastAPI application."""
    
    app = FastAPI(
        title="HomeoRAG API",
        description="Semantic search API for homeopathic remedy retrieval",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc"
    )
    
    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Initialize service (lazy loading)
    service: Optional[RetrievalService] = None
    
    def get_service() -> RetrievalService:
        nonlocal service
        if service is None:
            service = RetrievalService(enable_reranker=enable_reranker)
        return service
    
    # =========================================================================
    # ENDPOINTS
    # =========================================================================
    
    @app.get("/health", response_model=HealthResponse, tags=["Health"])
    async def health_check():
        """Check service health."""
        svc = get_service()
        
        return HealthResponse(
            status="healthy",
            chromadb="connected" if svc.vector_store else "disconnected",
            openai="configured" if svc.embedding_generator else "not configured",
            reranker="loaded" if svc.reranker else "not loaded"
        )
    
    @app.get("/stats", response_model=StatsResponse, tags=["Info"])
    async def get_stats():
        """Get collection statistics."""
        svc = get_service()
        stats = svc.get_stats()
        
        return StatsResponse(
            total_remedies=688,  # Known from preprocessing
            total_chunks=stats.get("total_documents", 0),
            collection_name=stats.get("collection_name", "homeo_remedies"),
            embedding_model=stats.get("embedding_model", "text-embedding-3-small"),
            reranker_model=stats.get("reranker_model")
        )
    
    @app.post("/search", response_model=SearchResponse, tags=["Search"])
    async def search(request: SearchRequest):
        """
        Basic semantic search.
        
        Uses vector similarity to find relevant remedy chunks.
        """
        svc = get_service()
        start_time = time.time()
        
        results = svc.search(
            query=request.query,
            top_k=request.top_k,
            section_filter=request.section_filter,
            remedy_filter=request.remedy_filter
        )
        
        search_time = (time.time() - start_time) * 1000
        
        # Format results
        formatted_results = []
        for rank, r in enumerate(results, 1):
            formatted_results.append(SearchResult(
                chunk_id=r.get("id", ""),
                remedy_id=r.get("metadata", {}).get("remedy_id", ""),
                remedy_name=r.get("metadata", {}).get("remedy_name", ""),
                section=r.get("metadata", {}).get("section", ""),
                text=r.get("document", ""),
                similarity=r.get("similarity", 0),
                rank=rank
            ))
        
        return SearchResponse(
            query=request.query,
            total_results=len(formatted_results),
            search_time_ms=round(search_time, 2),
            reranking_applied=False,
            results=formatted_results
        )
    
    @app.post("/search/rerank", response_model=SearchResponse, tags=["Search"])
    async def search_with_rerank(request: SearchRequest):
        """
        Search with cross-encoder reranking.
        
        Retrieves more candidates initially, then reranks using
        a cross-encoder for more accurate relevance scores.
        """
        svc = get_service()
        
        if not svc.reranker:
            raise HTTPException(
                status_code=503,
                detail="Reranker not available. Install sentence-transformers."
            )
        
        start_time = time.time()
        
        results = svc.search_with_rerank(
            query=request.query,
            top_k=request.top_k,
            initial_k=min(request.top_k * 5, 100),
            section_filter=request.section_filter
        )
        
        search_time = (time.time() - start_time) * 1000
        
        # Format results
        formatted_results = []
        for rank, r in enumerate(results, 1):
            formatted_results.append(SearchResult(
                chunk_id=r.get("id", ""),
                remedy_id=r.get("metadata", {}).get("remedy_id", ""),
                remedy_name=r.get("metadata", {}).get("remedy_name", ""),
                section=r.get("metadata", {}).get("section", ""),
                text=r.get("document", ""),
                similarity=r.get("similarity", 0),
                rerank_score=r.get("rerank_score"),
                rank=rank
            ))
        
        return SearchResponse(
            query=request.query,
            total_results=len(formatted_results),
            search_time_ms=round(search_time, 2),
            reranking_applied=True,
            results=formatted_results
        )
    
    @app.post("/search/hybrid", response_model=SearchResponse, tags=["Search"])
    async def search_hybrid(request: SearchRequest):
        """
        Hybrid search combining vector similarity and reranking.
        
        Combines embedding similarity (30%) with cross-encoder score (70%)
        for balanced retrieval quality.
        """
        svc = get_service()
        
        if not svc.hybrid_reranker:
            raise HTTPException(
                status_code=503,
                detail="Hybrid reranker not available."
            )
        
        start_time = time.time()
        
        results = svc.search_hybrid(
            query=request.query,
            top_k=request.top_k,
            initial_k=min(request.top_k * 5, 100),
            section_filter=request.section_filter
        )
        
        search_time = (time.time() - start_time) * 1000
        
        # Format results
        formatted_results = []
        for rank, r in enumerate(results, 1):
            formatted_results.append(SearchResult(
                chunk_id=r.get("id", ""),
                remedy_id=r.get("metadata", {}).get("remedy_id", ""),
                remedy_name=r.get("metadata", {}).get("remedy_name", ""),
                section=r.get("metadata", {}).get("section", ""),
                text=r.get("document", ""),
                similarity=r.get("similarity", 0),
                rerank_score=r.get("rerank_score"),
                hybrid_score=r.get("hybrid_score"),
                rank=rank
            ))
        
        return SearchResponse(
            query=request.query,
            total_results=len(formatted_results),
            search_time_ms=round(search_time, 2),
            reranking_applied=True,
            results=formatted_results
        )
    
    return app


# =============================================================================
# CLI RUNNER
# =============================================================================

def run_server(host: str = "0.0.0.0", 
               port: int = 8080,
               reload: bool = False,
               enable_reranker: bool = True):
    """Run the API server."""
    
    if not FASTAPI_AVAILABLE:
        print("❌ FastAPI not installed. Run: uv add fastapi uvicorn")
        return
    
    print(f"""
╔══════════════════════════════════════════════════════════╗
║                    HomeoRAG API Server                    ║
╠══════════════════════════════════════════════════════════╣
║  Endpoints:                                               ║
║    GET  /health          - Health check                   ║
║    GET  /stats           - Collection statistics          ║
║    POST /search          - Basic semantic search          ║
║    POST /search/rerank   - Search with reranking          ║
║    POST /search/hybrid   - Hybrid search                  ║
║                                                           ║
║  Documentation:                                           ║
║    http://{host}:{port}/docs     - Swagger UI             ║
║    http://{host}:{port}/redoc    - ReDoc                  ║
╚══════════════════════════════════════════════════════════╝
    """)
    
    app = create_app(enable_reranker=enable_reranker)
    
    uvicorn.run(
        app,
        host=host,
        port=port,
        reload=reload,
        log_level="info"
    )


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="HomeoRAG Retrieval API")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind")
    parser.add_argument("--port", type=int, default=8080, help="Port to bind")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    parser.add_argument("--no-reranker", action="store_true", help="Disable reranker")
    
    args = parser.parse_args()
    
    run_server(
        host=args.host,
        port=args.port,
        reload=args.reload,
        enable_reranker=not args.no_reranker
    )