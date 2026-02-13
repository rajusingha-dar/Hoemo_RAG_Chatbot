"""
Reranker Module for HomeoRAG

Reranks retrieved chunks using cross-encoder models to improve retrieval quality.

Cross-encoder vs Bi-encoder:
- Bi-encoder (embeddings): Fast, but query and document encoded separately
- Cross-encoder (reranker): Slower, but considers query-document interaction together

Typical improvement: 15-25% better relevance in top-k results

Author: HomeoRAG Team
"""

import os
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class RerankerConfig:
    """Configuration for reranker."""
    # Model selection
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    
    # Reranking settings
    top_k: int = 5              # Final number of results after reranking
    initial_k: int = 20         # Number of candidates to retrieve before reranking
    
    # Score settings
    score_threshold: float = 0.0  # Minimum score to include
    normalize_scores: bool = True  # Normalize scores to 0-1 range
    
    # Device
    device: str = "cpu"  # "cpu" or "cuda"


# =============================================================================
# CROSS-ENCODER RERANKER
# =============================================================================

class CrossEncoderReranker:
    """
    Reranker using sentence-transformers CrossEncoder.
    """
    
    def __init__(self, config: Optional[RerankerConfig] = None):
        """
        Initialize the cross-encoder reranker.
        
        Args:
            config: Reranker configuration
        """
        self.config = config or RerankerConfig()
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the cross-encoder model."""
        try:
            from sentence_transformers import CrossEncoder
            
            logger.info(f"📥 Loading reranker model: {self.config.model_name}")
            self.model = CrossEncoder(
                self.config.model_name,
                device=self.config.device
            )
            logger.info(f"✅ Reranker loaded on {self.config.device}")
            
        except ImportError:
            raise ImportError(
                "sentence-transformers required for reranking. "
                "Install with: pip install sentence-transformers"
            )
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = None,
        return_scores: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Rerank documents based on query relevance.
        
        Args:
            query: User query
            documents: List of document dicts (must have 'content', 'text', or 'document' key)
            top_k: Number of top results to return
            return_scores: Whether to add rerank_score to results
            
        Returns:
            Reranked list of documents
        """
        if not documents:
            return []
        
        k = top_k or self.config.top_k
        
        # Extract text from documents
        texts = []
        for doc in documents:
            text = doc.get("content") or doc.get("text") or doc.get("document") or ""
            texts.append(text)
        
        # Create query-document pairs
        pairs = [(query, text) for text in texts]
        
        # Get cross-encoder scores
        logger.info(f"🔄 Reranking {len(documents)} documents...")
        scores = self.model.predict(pairs)
        
        # Normalize scores if configured
        if self.config.normalize_scores and len(scores) > 0:
            min_score = min(scores)
            max_score = max(scores)
            if max_score > min_score:
                scores = [(s - min_score) / (max_score - min_score) for s in scores]
            else:
                scores = [1.0 for _ in scores]
        
        # Combine documents with scores
        scored_docs = list(zip(documents, scores))
        
        # Sort by score (descending)
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        # Apply threshold filter
        if self.config.score_threshold > 0:
            scored_docs = [
                (doc, score) for doc, score in scored_docs 
                if score >= self.config.score_threshold
            ]
        
        # Take top-k
        top_docs = scored_docs[:k]
        
        # Add scores to documents
        result = []
        for doc, score in top_docs:
            doc_copy = doc.copy()
            if return_scores:
                doc_copy["rerank_score"] = float(score)
                # Keep original score for comparison
                if "similarity" in doc:
                    doc_copy["original_score"] = doc["similarity"]
                elif "score" in doc:
                    doc_copy["original_score"] = doc["score"]
            result.append(doc_copy)
        
        logger.info(f"✅ Reranked to top {len(result)} documents")
        
        return result
    
    def rerank_with_details(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = None
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Rerank with detailed statistics.
        
        Returns:
            Tuple of (reranked_docs, statistics)
        """
        import time
        
        start_time = time.time()
        
        # Get original order
        original_ids = [
            doc.get("id") or doc.get("chunk_id") or i 
            for i, doc in enumerate(documents)
        ]
        
        # Rerank
        reranked = self.rerank(query, documents, top_k, return_scores=True)
        
        elapsed = time.time() - start_time
        
        # Get new order
        new_ids = [
            doc.get("id") or doc.get("chunk_id") or i 
            for i, doc in enumerate(reranked)
        ]
        
        # Calculate position changes
        position_changes = []
        for new_pos, doc_id in enumerate(new_ids):
            if doc_id in original_ids:
                old_pos = original_ids.index(doc_id)
                change = old_pos - new_pos  # Positive = moved up
                position_changes.append({
                    "id": doc_id,
                    "old_position": old_pos + 1,
                    "new_position": new_pos + 1,
                    "change": change
                })
        
        stats = {
            "input_count": len(documents),
            "output_count": len(reranked),
            "time_seconds": elapsed,
            "model": self.config.model_name,
            "position_changes": position_changes,
            "avg_score": sum(d.get("rerank_score", 0) for d in reranked) / len(reranked) if reranked else 0
        }
        
        return reranked, stats


# =============================================================================
# FACTORY FUNCTION
# =============================================================================

def create_reranker(
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    top_k: int = 5,
    initial_k: int = 20,
    device: str = "cpu"
) -> CrossEncoderReranker:
    """
    Factory function to create reranker.
    
    Args:
        model_name: Cross-encoder model name
        top_k: Final number of results
        initial_k: Initial retrieval count
        device: "cpu" or "cuda"
        
    Returns:
        CrossEncoderReranker instance
    """
    config = RerankerConfig(
        model_name=model_name,
        top_k=top_k,
        initial_k=initial_k,
        device=device
    )
    return CrossEncoderReranker(config)


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("🧪 Testing Reranker")
    print("=" * 60)
    
    # Create reranker
    reranker = CrossEncoderReranker()
    
    # Test data
    query = "What remedies help with anxiety and fear?"
    
    mock_documents = [
        {"id": "1", "content": "LYCOPERSICUM: Heart symptoms with anxiety.", "similarity": 0.42},
        {"id": "2", "content": "ACONITUM: Great fear, anxiety, restlessness.", "similarity": 0.40},
        {"id": "3", "content": "MANGANUM: Anxiety and fear better lying down.", "similarity": 0.41},
        {"id": "4", "content": "ARSENICUM: Anguish, restlessness, fear of death.", "similarity": 0.38},
        {"id": "5", "content": "BELLADONNA: Violent headache with throbbing.", "similarity": 0.35},
    ]
    
    print(f"\n📝 Query: {query}")
    
    print("\n📊 BEFORE Reranking:")
    for i, doc in enumerate(mock_documents, 1):
        print(f"   {i}. ID={doc['id']}: {doc['similarity']:.2%}")
    
    # Rerank
    reranked, stats = reranker.rerank_with_details(query, mock_documents, top_k=5)
    
    print("\n📊 AFTER Reranking:")
    for i, doc in enumerate(reranked, 1):
        orig = doc.get('original_score', 0)
        new = doc.get('rerank_score', 0)
        print(f"   {i}. ID={doc['id']}: {new:.2%} (was {orig:.2%})")
    
    print(f"\n⏱️ Time: {stats['time_seconds']*1000:.0f}ms")
    print("\n✅ Test complete!")