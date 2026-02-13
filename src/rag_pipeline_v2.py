"""
HomeoRAG - Complete RAG Pipeline with Reranking

End-to-end Retrieval-Augmented Generation with optional reranking.

Pipeline:
    1. Query → Embedding
    2. Vector Search (retrieve initial_k candidates)
    3. Reranking (optional, narrow to top_k)
    4. LLM Generation with context
    5. Response with sources

Author: HomeoRAG Team
"""

import os
import sys
from pathlib import Path
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import project modules
from config import (
    OPENAI_API_KEY, 
    LLM_CONFIG, 
    RETRIEVAL_CONFIG,
    EMBEDDING_CONFIG
)
from vectorstore import ChromaVectorStore, ChromaConfig
from embeddings import OpenAIEmbeddingGenerator, EmbeddingConfig

# OpenAI for LLM
from openai import OpenAI


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class RetrievedChunk:
    """A chunk retrieved from the vector store."""
    chunk_id: str
    content: str
    remedy_name: str
    section: str
    similarity_score: float
    rerank_score: float = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def final_score(self) -> float:
        """Return rerank score if available, else similarity score."""
        return self.rerank_score if self.rerank_score is not None else self.similarity_score


@dataclass
class RAGResponse:
    """Complete RAG pipeline response."""
    query: str
    answer: str
    sources: List[RetrievedChunk]
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost: float
    reranking_used: bool = False
    retrieval_time_ms: float = 0.0
    rerank_time_ms: float = 0.0
    generation_time_ms: float = 0.0
    
    @property
    def total_time_ms(self) -> float:
        return self.retrieval_time_ms + self.rerank_time_ms + self.generation_time_ms
    
    def format_with_sources(self) -> str:
        """Format response with source citations."""
        sources_text = "\n\n📚 **Sources:**"
        for i, source in enumerate(self.sources, 1):
            score = source.final_score
            sources_text += f"\n  {i}. {source.remedy_name}"
            if source.section:
                sources_text += f" ({source.section})"
            sources_text += f" - Relevance: {score:.1%}"
            if source.rerank_score is not None:
                sources_text += " [reranked]"
        
        return f"{self.answer}{sources_text}"


# =============================================================================
# RAG PIPELINE WITH RERANKING
# =============================================================================

class HomeoRAGPipeline:
    """
    Complete RAG Pipeline with optional reranking.
    
    Two-stage retrieval:
        1. Bi-encoder (fast): Retrieve initial_k candidates using embeddings
        2. Cross-encoder (accurate): Rerank to top_k using query-doc interaction
    """
    
    # Pricing per 1M tokens
    PRICING = {
        "gpt-4o": {"input": 2.50, "output": 10.00},
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},
    }
    
    def __init__(
        self,
        chroma_mode: str = "docker",
        chroma_host: str = "localhost",
        chroma_port: int = 8000,
        collection_name: str = "homeo_remedies",
        llm_model: str = None,
        temperature: float = None,
        top_k: int = None,
        use_reranking: bool = True,
        initial_k: int = 20,
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):
        """
        Initialize the RAG pipeline.
        
        Args:
            chroma_mode: "docker" or "persistent"
            chroma_host: ChromaDB host
            chroma_port: ChromaDB port
            collection_name: Name of the ChromaDB collection
            llm_model: Override LLM model from config
            temperature: Override temperature from config
            top_k: Final number of chunks to use (after reranking)
            use_reranking: Whether to use cross-encoder reranking
            initial_k: Number of candidates to retrieve before reranking
            reranker_model: Cross-encoder model name
        """
        import time
        
        print("=" * 60)
        print("🏥 Initializing HomeoRAG Pipeline")
        print("=" * 60)
        
        # Configuration
        self.llm_model = llm_model or LLM_CONFIG["model"]
        self.temperature = temperature if temperature is not None else LLM_CONFIG["temperature"]
        self.max_tokens = LLM_CONFIG["max_tokens"]
        self.top_k = top_k or RETRIEVAL_CONFIG["top_k"]
        self.use_reranking = use_reranking
        self.initial_k = initial_k if use_reranking else self.top_k
        
        # Initialize OpenAI client for LLM
        if not OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY not found. Check your .env file.")
        
        self.llm_client = OpenAI(api_key=OPENAI_API_KEY)
        print(f"✅ LLM initialized: {self.llm_model}")
        
        # Initialize embedding generator
        embedding_config = EmbeddingConfig(model=EMBEDDING_CONFIG["model"])
        self.embedder = OpenAIEmbeddingGenerator(embedding_config)
        
        # Initialize ChromaDB vector store
        chroma_config = ChromaConfig(
            mode=chroma_mode,
            host=chroma_host,
            port=chroma_port,
            collection_name=collection_name
        )
        self.vector_store = ChromaVectorStore(chroma_config)
        self.vector_store.get_or_create_collection()
        
        # Initialize reranker if enabled
        self.reranker = None
        if use_reranking:
            try:
                from reranking import CrossEncoderReranker, RerankerConfig
                
                reranker_config = RerankerConfig(
                    model_name=reranker_model,
                    top_k=self.top_k,
                    initial_k=self.initial_k
                )
                self.reranker = CrossEncoderReranker(reranker_config)
                print(f"✅ Reranker initialized: {reranker_model}")
            except ImportError as e:
                print(f"⚠️ Reranking disabled: {e}")
                print("   Install with: pip install sentence-transformers")
                self.use_reranking = False
        
        print(f"✅ Retrieval: initial_k={self.initial_k}, final top_k={self.top_k}")
        print(f"✅ Reranking: {'enabled' if self.use_reranking else 'disabled'}")
        print("=" * 60)
    
    def retrieve(
        self,
        query: str,
        top_k: int = None,
        section_filter: str = None,
        use_reranking: bool = None
    ) -> List[RetrievedChunk]:
        """
        Retrieve and optionally rerank chunks.
        
        Args:
            query: User query
            top_k: Final number of chunks
            section_filter: Filter by section
            use_reranking: Override instance setting
            
        Returns:
            List of retrieved (and optionally reranked) chunks
        """
        import time
        
        k = top_k or self.top_k
        rerank = use_reranking if use_reranking is not None else self.use_reranking
        
        # Determine how many to retrieve initially
        retrieve_k = self.initial_k if rerank and self.reranker else k
        
        # Build metadata filter
        where = None
        if section_filter:
            where = {"section": section_filter}
        
        # Stage 1: Vector search
        start = time.time()
        results = self.vector_store.search_by_text(
            query_text=query,
            embedding_generator=self.embedder,
            n_results=retrieve_k,
            where=where
        )
        retrieval_time = (time.time() - start) * 1000
        
        # Stage 2: Reranking (if enabled)
        rerank_time = 0.0
        if rerank and self.reranker and results:
            start = time.time()
            results = self.reranker.rerank(query, results, top_k=k)
            rerank_time = (time.time() - start) * 1000
        
        # Convert to RetrievedChunk objects
        chunks = []
        for result in results[:k]:
            chunk = RetrievedChunk(
                chunk_id=result.get("id", ""),
                content=result.get("document", ""),
                remedy_name=result.get("metadata", {}).get("remedy_name", "Unknown"),
                section=result.get("metadata", {}).get("section", ""),
                similarity_score=result.get("similarity", result.get("original_score", 0.0)),
                rerank_score=result.get("rerank_score"),
                metadata=result.get("metadata", {})
            )
            chunks.append(chunk)
        
        return chunks, retrieval_time, rerank_time
    
    def _build_system_prompt(self) -> str:
        """Build the system prompt for homeopathy RAG."""
        return """You are a knowledgeable homeopathy assistant specializing in Boericke's Materia Medica.

Your role is to provide accurate, helpful information about homeopathic remedies based ONLY on the provided context.

Guidelines:
1. Answer questions using ONLY the information from the provided context
2. If the context doesn't contain relevant information, say so clearly
3. When mentioning remedies, include their key symptoms and indications
4. Be precise about potencies and dosages when mentioned in context
5. Always cite which remedy or section your answer comes from
6. If multiple remedies are relevant, compare their key differentiating symptoms
7. Never make up information not present in the context

Format your responses clearly and professionally."""

    def _build_user_prompt(self, query: str, chunks: List[RetrievedChunk]) -> str:
        """Build the user prompt with query and retrieved context."""
        # Format context
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            header = f"[Source {i}: {chunk.remedy_name}"
            if chunk.section:
                header += f" - {chunk.section}"
            header += "]"
            context_parts.append(f"{header}\n{chunk.content}")
        
        formatted_context = "\n\n---\n\n".join(context_parts)
        
        prompt = f"""CONTEXT FROM BOERICKE'S MATERIA MEDICA:
{formatted_context}

---

USER QUESTION: {query}

Please provide a comprehensive answer based on the context above. Cite the specific remedies you reference."""

        return prompt
    
    def _calculate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Calculate cost based on token usage."""
        pricing = self.PRICING.get(self.llm_model, {"input": 0.0, "output": 0.0})
        
        input_cost = (prompt_tokens / 1_000_000) * pricing["input"]
        output_cost = (completion_tokens / 1_000_000) * pricing["output"]
        
        return input_cost + output_cost
    
    def generate(
        self,
        query: str,
        chunks: List[RetrievedChunk]
    ) -> tuple:
        """
        Generate answer using LLM with retrieved context.
        
        Returns:
            Tuple of (answer, usage_dict, generation_time_ms)
        """
        import time
        
        if not chunks:
            return (
                "I couldn't find relevant information in the knowledge base to answer your question.",
                {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                0.0
            )
        
        # Build prompts
        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(query, chunks)
        
        # Call LLM
        start = time.time()
        response = self.llm_client.chat.completions.create(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        generation_time = (time.time() - start) * 1000
        
        answer = response.choices[0].message.content
        usage = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens
        }
        
        return answer, usage, generation_time
    
    def query(
        self,
        question: str,
        top_k: int = None,
        section_filter: str = None,
        use_reranking: bool = None,
        verbose: bool = True
    ) -> RAGResponse:
        """
        Execute the full RAG pipeline.
        
        Args:
            question: User's question
            top_k: Number of chunks to use
            section_filter: Filter by section
            use_reranking: Override reranking setting
            verbose: Print progress
            
        Returns:
            RAGResponse with answer and sources
        """
        rerank = use_reranking if use_reranking is not None else self.use_reranking
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"🔍 Query: {question}")
            print(f"{'='*60}")
        
        # Step 1: Retrieve (and optionally rerank)
        if verbose:
            print(f"\n📥 Step 1: Retrieving chunks (reranking: {'ON' if rerank else 'OFF'})...")
        
        chunks, retrieval_time, rerank_time = self.retrieve(
            question, 
            top_k=top_k, 
            section_filter=section_filter,
            use_reranking=rerank
        )
        
        if verbose:
            print(f"   Retrieved {len(chunks)} chunks in {retrieval_time:.0f}ms")
            if rerank and rerank_time > 0:
                print(f"   Reranked in {rerank_time:.0f}ms")
            
            for i, chunk in enumerate(chunks, 1):
                score = chunk.final_score
                score_type = "rerank" if chunk.rerank_score is not None else "similarity"
                print(f"   {i}. {chunk.remedy_name} ({chunk.section}) - {score:.1%} [{score_type}]")
        
        # Step 2: Generate
        if verbose:
            print("\n🤖 Step 2: Generating response...")
        
        answer, usage, generation_time = self.generate(question, chunks)
        cost = self._calculate_cost(usage["prompt_tokens"], usage["completion_tokens"])
        
        response = RAGResponse(
            query=question,
            answer=answer,
            sources=chunks,
            model=self.llm_model,
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            total_tokens=usage["total_tokens"],
            cost=cost,
            reranking_used=rerank and rerank_time > 0,
            retrieval_time_ms=retrieval_time,
            rerank_time_ms=rerank_time,
            generation_time_ms=generation_time
        )
        
        if verbose:
            print(f"\n{'='*60}")
            print("📝 RESPONSE")
            print(f"{'='*60}")
            print(f"\n{response.answer}")
            
            print(f"\n{'-'*60}")
            print("📊 STATISTICS")
            print(f"{'-'*60}")
            print(f"   Model: {response.model}")
            print(f"   Tokens: {response.total_tokens}")
            print(f"   Cost: ${response.cost:.6f}")
            print(f"   Reranking: {'✅' if response.reranking_used else '❌'}")
            
            print(f"\n⏱️ TIMING:")
            print(f"   Retrieval: {response.retrieval_time_ms:.0f}ms")
            if response.reranking_used:
                print(f"   Reranking: {response.rerank_time_ms:.0f}ms")
            print(f"   Generation: {response.generation_time_ms:.0f}ms")
            print(f"   Total: {response.total_time_ms:.0f}ms")
            
            print(f"\n📚 SOURCES:")
            for i, source in enumerate(response.sources, 1):
                score = source.final_score
                marker = "🔄" if source.rerank_score is not None else "📊"
                print(f"   {i}. {source.remedy_name} ({source.section}) - {score:.1%} {marker}")
        
        return response


# =============================================================================
# COMPARISON FUNCTION
# =============================================================================

def compare_with_without_reranking(question: str, pipeline: HomeoRAGPipeline = None):
    """
    Compare results with and without reranking.
    
    Args:
        question: Query to test
        pipeline: Existing pipeline (creates new if None)
    """
    if pipeline is None:
        pipeline = HomeoRAGPipeline(use_reranking=True)
    
    print("\n" + "=" * 70)
    print("📊 COMPARISON: With vs Without Reranking")
    print("=" * 70)
    print(f"Query: {question}\n")
    
    # Without reranking
    print("-" * 70)
    print("❌ WITHOUT Reranking (embedding similarity only):")
    print("-" * 70)
    
    chunks_no_rerank, _, _ = pipeline.retrieve(question, use_reranking=False)
    for i, chunk in enumerate(chunks_no_rerank, 1):
        print(f"   {i}. {chunk.remedy_name} ({chunk.section}) - {chunk.similarity_score:.1%}")
    
    # With reranking
    print("\n" + "-" * 70)
    print("✅ WITH Reranking (cross-encoder):")
    print("-" * 70)
    
    chunks_rerank, ret_time, rerank_time = pipeline.retrieve(question, use_reranking=True)
    for i, chunk in enumerate(chunks_rerank, 1):
        orig = chunk.similarity_score
        new = chunk.rerank_score or orig
        change = "↑" if new > orig else "↓" if new < orig else "="
        print(f"   {i}. {chunk.remedy_name} ({chunk.section}) - {new:.1%} (was {orig:.1%}) {change}")
    
    print(f"\n⏱️ Reranking added {rerank_time:.0f}ms latency")
    
    # Check for order changes
    ids_before = [c.chunk_id for c in chunks_no_rerank]
    ids_after = [c.chunk_id for c in chunks_rerank]
    
    if ids_before != ids_after:
        print("📍 Order changed after reranking!")
    else:
        print("📍 Order unchanged (but scores updated)")


# =============================================================================
# INTERACTIVE MODE
# =============================================================================

def run_interactive():
    """Run interactive Q&A session."""
    
    print("\n" + "=" * 60)
    print("🏥 HomeoRAG - Interactive Mode (with Reranking)")
    print("=" * 60)
    print("\nCommands:")
    print("  'quit' - Exit")
    print("  'cost' - Show session stats")
    print("  'rerank on/off' - Toggle reranking")
    print("  'compare' - Compare with/without reranking")
    print("-" * 60)
    
    # Initialize pipeline
    try:
        pipeline = HomeoRAGPipeline(use_reranking=True)
    except Exception as e:
        print(f"\n❌ Failed to initialize: {e}")
        return
    
    # Session stats
    total_queries = 0
    total_cost = 0.0
    reranking_enabled = True
    
    while True:
        try:
            status = "🔄" if reranking_enabled else "📊"
            query = input(f"\n{status} Your question: ").strip()
            
            if not query:
                continue
            
            if query.lower() in ['quit', 'exit', 'q']:
                break
            
            if query.lower() == 'cost':
                print(f"\n📊 Session: {total_queries} queries, ${total_cost:.6f}")
                continue
            
            if query.lower() == 'rerank on':
                reranking_enabled = True
                print("✅ Reranking enabled")
                continue
            
            if query.lower() == 'rerank off':
                reranking_enabled = False
                print("❌ Reranking disabled")
                continue
            
            if query.lower() == 'compare':
                test_q = input("   Enter query to compare: ").strip()
                if test_q:
                    compare_with_without_reranking(test_q, pipeline)
                continue
            
            # Execute query
            response = pipeline.query(
                question=query,
                use_reranking=reranking_enabled,
                verbose=True
            )
            
            total_queries += 1
            total_cost += response.cost
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
    
    print(f"\n👋 Session: {total_queries} queries, ${total_cost:.6f}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="HomeoRAG with Reranking")
    parser.add_argument("--query", "-q", type=str, help="Single query")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive mode")
    parser.add_argument("--compare", "-c", type=str, help="Compare with/without reranking")
    parser.add_argument("--no-rerank", action="store_true", help="Disable reranking")
    parser.add_argument("--top-k", "-k", type=int, default=5, help="Top-k results")
    
    args = parser.parse_args()
    
    if args.interactive:
        run_interactive()
        return
    
    if args.compare:
        pipeline = HomeoRAGPipeline(use_reranking=True)
        compare_with_without_reranking(args.compare, pipeline)
        return
    
    if args.query:
        pipeline = HomeoRAGPipeline(use_reranking=not args.no_rerank)
        pipeline.query(args.query, top_k=args.top_k)
        return
    
    # Default: test query with comparison
    print("Running test with comparison...")
    pipeline = HomeoRAGPipeline(use_reranking=True)
    compare_with_without_reranking("What remedies help with anxiety and fear?", pipeline)


if __name__ == "__main__":
    main()