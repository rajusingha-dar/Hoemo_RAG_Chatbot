"""
Reranking Module for HomeoRAG

Improves search quality using cross-encoder models for reranking.

Cross-encoders process query-document pairs together, providing more
accurate relevance scores than bi-encoder (embedding) similarity alone.

Models supported:
    - cross-encoder/ms-marco-MiniLM-L-6-v2 (fast, good quality)
    - cross-encoder/ms-marco-MiniLM-L-12-v2 (balanced)
    - BAAI/bge-reranker-base (high quality)
    - BAAI/bge-reranker-large (best quality, slower)

Author: HomeoRAG Team
"""

import os
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import time

# Sentence Transformers for cross-encoder
try:
    from sentence_transformers import CrossEncoder
    CROSS_ENCODER_AVAILABLE = True
except ImportError:
    CROSS_ENCODER_AVAILABLE = False
    print("⚠️ sentence-transformers not installed. Run: uv add sentence-transformers")


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class RerankerConfig:
    """Configuration for reranking."""
    # Model options:
    # - "cross-encoder/ms-marco-MiniLM-L-6-v2" (fast, 22M params)
    # - "cross-encoder/ms-marco-MiniLM-L-12-v2" (balanced, 33M params)
    # - "BAAI/bge-reranker-base" (good, 278M params)
    # - "BAAI/bge-reranker-large" (best, 560M params)
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    
    # Reranking settings
    top_k: int = 10  # Number of results to return after reranking
    batch_size: int = 32  # Batch size for scoring
    
    # Device settings
    device: Optional[str] = None  # None = auto-detect (cuda/cpu)


# =============================================================================
# CROSS-ENCODER RERANKER
# =============================================================================

class CrossEncoderReranker:
    """
    Reranks search results using a cross-encoder model.
    
    Cross-encoders provide more accurate relevance scores by processing
    the query and document together, capturing fine-grained interactions.
    """
    
    def __init__(self, config: Optional[RerankerConfig] = None):
        """
        Initialize the reranker.
        
        Args:
            config: Reranker configuration
        """
        if not CROSS_ENCODER_AVAILABLE:
            raise ImportError(
                "sentence-transformers not installed. "
                "Run: uv add sentence-transformers"
            )
        
        self.config = config or RerankerConfig()
        self.model = None
        self._load_model()
    
    def _load_model(self) -> None:
        """Load the cross-encoder model."""
        print(f"🔄 Loading reranker model: {self.config.model_name}...")
        start_time = time.time()
        
        self.model = CrossEncoder(
            self.config.model_name,
            max_length=512,
            device=self.config.device
        )
        
        load_time = time.time() - start_time
        print(f"✅ Reranker loaded in {load_time:.1f}s")
    
    def rerank(self, 
               query: str, 
               documents: List[str],
               top_k: Optional[int] = None) -> List[Tuple[int, float]]:
        """
        Rerank documents based on relevance to query.
        
        Args:
            query: Search query
            documents: List of document texts
            top_k: Number of top results to return
            
        Returns:
            List of (original_index, score) tuples, sorted by score descending
        """
        if not documents:
            return []
        
        top_k = top_k or self.config.top_k
        
        # Create query-document pairs
        pairs = [[query, doc] for doc in documents]
        
        # Score all pairs
        scores = self.model.predict(
            pairs,
            batch_size=self.config.batch_size,
            show_progress_bar=False
        )
        
        # Create (index, score) pairs and sort by score descending
        indexed_scores = list(enumerate(scores))
        indexed_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Return top_k results
        return indexed_scores[:top_k]
    
    def rerank_results(self,
                       query: str,
                       results: List[Dict],
                       text_key: str = "document",
                       top_k: Optional[int] = None) -> List[Dict]:
        """
        Rerank search results and return updated list.
        
        Args:
            query: Search query
            results: List of result dictionaries
            text_key: Key for document text in results
            top_k: Number of top results to return
            
        Returns:
            Reranked results with added 'rerank_score' field
        """
        if not results:
            return []
        
        # Extract documents
        documents = [r.get(text_key, "") for r in results]
        
        # Rerank
        reranked_indices = self.rerank(query, documents, top_k)
        
        # Build reranked results
        reranked_results = []
        for rank, (original_idx, score) in enumerate(reranked_indices):
            result = results[original_idx].copy()
            result["rerank_score"] = float(score)
            result["rerank_rank"] = rank + 1
            result["original_rank"] = original_idx + 1
            reranked_results.append(result)
        
        return reranked_results


# =============================================================================
# HYBRID RERANKER (Combines multiple signals)
# =============================================================================

class HybridReranker:
    """
    Combines multiple ranking signals for improved results.
    
    Signals:
        - Vector similarity (from initial retrieval)
        - Cross-encoder score (semantic reranking)
        - Optional: BM25 score (keyword matching)
    """
    
    def __init__(self,
                 cross_encoder_config: Optional[RerankerConfig] = None,
                 vector_weight: float = 0.3,
                 rerank_weight: float = 0.7):
        """
        Initialize hybrid reranker.
        
        Args:
            cross_encoder_config: Config for cross-encoder
            vector_weight: Weight for vector similarity score
            rerank_weight: Weight for cross-encoder score
        """
        self.cross_encoder = CrossEncoderReranker(cross_encoder_config)
        self.vector_weight = vector_weight
        self.rerank_weight = rerank_weight
    
    def rerank(self,
               query: str,
               results: List[Dict],
               top_k: int = 10) -> List[Dict]:
        """
        Rerank using hybrid scoring.
        
        Args:
            query: Search query
            results: Initial search results (must have 'similarity' field)
            top_k: Number of results to return
            
        Returns:
            Reranked results with hybrid scores
        """
        if not results:
            return []
        
        # Get cross-encoder scores
        documents = [r.get("document", "") for r in results]
        rerank_scores = self.cross_encoder.rerank(query, documents, top_k=len(results))
        
        # Create score lookup
        rerank_score_map = {idx: score for idx, score in rerank_scores}
        
        # Normalize scores to 0-1 range
        if rerank_score_map:
            max_rerank = max(rerank_score_map.values())
            min_rerank = min(rerank_score_map.values())
            range_rerank = max_rerank - min_rerank if max_rerank != min_rerank else 1
        
        # Calculate hybrid scores
        hybrid_results = []
        for idx, result in enumerate(results):
            result = result.copy()
            
            # Get individual scores
            vector_score = result.get("similarity", 0)
            rerank_score = rerank_score_map.get(idx, 0)
            
            # Normalize rerank score to 0-1
            normalized_rerank = (rerank_score - min_rerank) / range_rerank if range_rerank else 0
            
            # Calculate hybrid score
            hybrid_score = (
                self.vector_weight * vector_score +
                self.rerank_weight * normalized_rerank
            )
            
            result["rerank_score"] = float(rerank_score)
            result["rerank_score_normalized"] = float(normalized_rerank)
            result["hybrid_score"] = float(hybrid_score)
            hybrid_results.append(result)
        
        # Sort by hybrid score
        hybrid_results.sort(key=lambda x: x["hybrid_score"], reverse=True)
        
        # Add final ranks
        for rank, result in enumerate(hybrid_results[:top_k]):
            result["final_rank"] = rank + 1
        
        return hybrid_results[:top_k]


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == "__main__":
    # Test reranker
    config = RerankerConfig(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    reranker = CrossEncoderReranker(config)
    
    # Test query and documents
    query = "stomach pain after eating"
    documents = [
        "Great pain immediately after eating. Sensitive to pressure.",
        "Headache with vertigo and nausea.",
        "Burning in stomach, worse after meals.",
        "Skin eruptions with intense itching.",
        "Cramping pain in abdomen after food.",
    ]
    
    print(f"\nQuery: {query}")
    print("-" * 50)
    
    # Rerank
    results = reranker.rerank(query, documents)
    
    for rank, (idx, score) in enumerate(results, 1):
        print(f"[{rank}] Score: {score:.3f} | {documents[idx][:60]}...")