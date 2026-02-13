"""
HomeoRAG - Complete RAG Pipeline
End-to-end Retrieval-Augmented Generation for Homeopathy Knowledge Base

This module connects:
    - ChromaDB Vector Store (retriever)
    - OpenAI Embeddings (query encoding)
    - OpenAI LLM (answer generation)

Usage:
    python rag_pipeline.py --query "What remedies help with anxiety?"
    python rag_pipeline.py --interactive
"""

import os
import sys
from pathlib import Path
from typing import List, Dict, Optional, Any
from dataclasses import dataclass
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
    metadata: Dict[str, Any]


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
    
    def format_with_sources(self) -> str:
        """Format response with source citations."""
        sources_text = "\n\n📚 **Sources:**"
        for i, source in enumerate(self.sources, 1):
            sources_text += f"\n  {i}. {source.remedy_name}"
            if source.section:
                sources_text += f" ({source.section})"
            sources_text += f" - Relevance: {source.similarity_score:.1%}"
        
        return f"{self.answer}{sources_text}"


# =============================================================================
# RAG PIPELINE
# =============================================================================

class HomeoRAGPipeline:
    """
    Complete RAG Pipeline for Homeopathy Knowledge Base.
    
    Pipeline steps:
        1. Encode query using OpenAI embeddings
        2. Retrieve relevant chunks from ChromaDB
        3. Build prompt with retrieved context
        4. Generate answer using OpenAI LLM
        5. Return formatted response with sources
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
        top_k: int = None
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
            top_k: Override top_k from config
        """
        print("=" * 60)
        print("🏥 Initializing HomeoRAG Pipeline")
        print("=" * 60)
        
        # Configuration
        self.llm_model = llm_model or LLM_CONFIG["model"]
        self.temperature = temperature if temperature is not None else LLM_CONFIG["temperature"]
        self.max_tokens = LLM_CONFIG["max_tokens"]
        self.top_k = top_k or RETRIEVAL_CONFIG["top_k"]
        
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
        
        print(f"✅ Retrieval configured: top_k={self.top_k}")
        print("=" * 60)
    
    def retrieve(
        self,
        query: str,
        top_k: int = None,
        section_filter: str = None
    ) -> List[RetrievedChunk]:
        """
        Retrieve relevant chunks from the vector store.
        
        Args:
            query: User query
            top_k: Number of chunks to retrieve
            section_filter: Filter by section (e.g., "MIND", "STOMACH")
            
        Returns:
            List of retrieved chunks
        """
        k = top_k or self.top_k
        
        # Build metadata filter
        where = None
        if section_filter:
            where = {"section": section_filter}
        
        # Search
        results = self.vector_store.search_by_text(
            query_text=query,
            embedding_generator=self.embedder,
            n_results=k,
            where=where
        )
        
        # Convert to RetrievedChunk objects
        chunks = []
        for result in results:
            chunk = RetrievedChunk(
                chunk_id=result.get("id", ""),
                content=result.get("document", ""),
                remedy_name=result.get("metadata", {}).get("remedy_name", "Unknown"),
                section=result.get("metadata", {}).get("section", ""),
                similarity_score=result.get("similarity", 0.0),
                metadata=result.get("metadata", {})
            )
            chunks.append(chunk)
        
        return chunks
    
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
    ) -> RAGResponse:
        """
        Generate answer using LLM with retrieved context.
        
        Args:
            query: User query
            chunks: Retrieved chunks
            
        Returns:
            RAGResponse with answer and metadata
        """
        if not chunks:
            return RAGResponse(
                query=query,
                answer="I couldn't find relevant information in the knowledge base to answer your question.",
                sources=[],
                model=self.llm_model,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                cost=0.0
            )
        
        # Build prompts
        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(query, chunks)
        
        # Call LLM
        response = self.llm_client.chat.completions.create(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        
        # Extract response
        answer = response.choices[0].message.content
        usage = response.usage
        cost = self._calculate_cost(usage.prompt_tokens, usage.completion_tokens)
        
        return RAGResponse(
            query=query,
            answer=answer,
            sources=chunks,
            model=self.llm_model,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            cost=cost
        )
    
    def query(
        self,
        question: str,
        top_k: int = None,
        section_filter: str = None,
        verbose: bool = True
    ) -> RAGResponse:
        """
        Execute the full RAG pipeline.
        
        Args:
            question: User's question
            top_k: Number of chunks to retrieve
            section_filter: Filter by section
            verbose: Print progress
            
        Returns:
            RAGResponse with answer and sources
        """
        if verbose:
            print(f"\n{'='*60}")
            print(f"🔍 Query: {question}")
            print(f"{'='*60}")
        
        # Step 1: Retrieve
        if verbose:
            print("\n📥 Step 1: Retrieving relevant chunks...")
        
        chunks = self.retrieve(question, top_k=top_k, section_filter=section_filter)
        
        if verbose:
            print(f"   Found {len(chunks)} relevant chunks:")
            for i, chunk in enumerate(chunks, 1):
                print(f"   {i}. {chunk.remedy_name} ({chunk.section}) - {chunk.similarity_score:.1%}")
        
        # Step 2: Generate
        if verbose:
            print("\n🤖 Step 2: Generating response...")
        
        response = self.generate(question, chunks)
        
        if verbose:
            print(f"\n{'='*60}")
            print("📝 RESPONSE")
            print(f"{'='*60}")
            print(f"\n{response.answer}")
            
            print(f"\n{'-'*60}")
            print("📊 STATISTICS")
            print(f"{'-'*60}")
            print(f"   Model: {response.model}")
            print(f"   Tokens: {response.total_tokens} (prompt: {response.prompt_tokens}, completion: {response.completion_tokens})")
            print(f"   Cost: ${response.cost:.6f}")
            
            print(f"\n📚 SOURCES:")
            for i, source in enumerate(response.sources, 1):
                print(f"   {i}. {source.remedy_name} ({source.section}) - {source.similarity_score:.1%}")
        
        return response


# =============================================================================
# INTERACTIVE MODE
# =============================================================================

def run_interactive():
    """Run interactive Q&A session."""
    
    print("\n" + "=" * 60)
    print("🏥 HomeoRAG - Interactive Mode")
    print("=" * 60)
    print("\nType your questions about homeopathic remedies.")
    print("Commands:")
    print("  'quit' or 'exit' - Exit the session")
    print("  'cost' - Show session statistics")
    print("  'filter:SECTION' - Filter by section (e.g., 'filter:MIND')")
    print("  'clear' - Clear filter")
    print("-" * 60)
    
    # Initialize pipeline
    try:
        pipeline = HomeoRAGPipeline()
    except Exception as e:
        print(f"\n❌ Failed to initialize: {e}")
        print("\nMake sure:")
        print("  1. ChromaDB is running: docker start chromadb")
        print("  2. Collection has data: python store_embeddings.py")
        print("  3. .env has OPENAI_API_KEY")
        return
    
    # Session stats
    total_queries = 0
    total_cost = 0.0
    section_filter = None
    
    while True:
        try:
            # Get input
            prompt = f"\n🔍 [{section_filter or 'ALL'}] Your question: "
            query = input(prompt).strip()
            
            if not query:
                continue
            
            # Handle commands
            if query.lower() in ['quit', 'exit', 'q']:
                break
            
            if query.lower() == 'cost':
                print(f"\n📊 Session Statistics:")
                print(f"   Total queries: {total_queries}")
                print(f"   Total cost: ${total_cost:.6f}")
                continue
            
            if query.lower().startswith('filter:'):
                section_filter = query.split(':', 1)[1].upper()
                print(f"✅ Filter set to: {section_filter}")
                continue
            
            if query.lower() == 'clear':
                section_filter = None
                print("✅ Filter cleared")
                continue
            
            # Execute query
            response = pipeline.query(
                question=query,
                section_filter=section_filter,
                verbose=True
            )
            
            # Update stats
            total_queries += 1
            total_cost += response.cost
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
    
    # Final stats
    print(f"\n{'='*60}")
    print("👋 Session ended")
    print(f"📊 Total queries: {total_queries}")
    print(f"💰 Total cost: ${total_cost:.6f}")
    print("=" * 60)


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="HomeoRAG - Homeopathy Knowledge Base Q&A"
    )
    parser.add_argument(
        "--query", "-q",
        type=str,
        help="Single query to execute"
    )
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Run in interactive mode"
    )
    parser.add_argument(
        "--top-k", "-k",
        type=int,
        default=5,
        help="Number of chunks to retrieve (default: 5)"
    )
    parser.add_argument(
        "--section", "-s",
        type=str,
        help="Filter by section (e.g., MIND, STOMACH)"
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        choices=["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
        help="LLM model to use"
    )
    
    args = parser.parse_args()
    
    # Interactive mode
    if args.interactive:
        run_interactive()
        return
    
    # Single query mode
    if args.query:
        pipeline = HomeoRAGPipeline(
            llm_model=args.model,
            top_k=args.top_k
        )
        
        response = pipeline.query(
            question=args.query,
            section_filter=args.section.upper() if args.section else None
        )
        return
    
    # Default: run a test query
    print("Running test query...")
    print("Use --interactive for Q&A mode or --query 'your question' for single query")
    print()
    
    pipeline = HomeoRAGPipeline()
    response = pipeline.query("What remedies help with anxiety and fear?")


if __name__ == "__main__":
    main()








# """
# RAG Pipeline - Connects Retriever to LLM Generator
# End-to-end pipeline for question answering with homeopathy knowledge base
# """

# import logging
# from typing import List, Dict, Any, Optional
# from dataclasses import dataclass

# from src.generation.llm_generator import LLMGenerator, GeneratedResponse

# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)


# @dataclass
# class RAGResponse:
#     """Complete RAG pipeline response"""
#     query: str
#     answer: str
#     sources: List[Dict[str, Any]]
#     retrieved_chunks: List[Dict[str, Any]]
#     model: str
#     total_tokens: int
#     cost: float
#     retrieval_scores: List[float]
    
#     def __repr__(self):
#         return f"RAGResponse(query='{self.query[:50]}...', sources={len(self.sources)}, tokens={self.total_tokens})"
    
#     def format_answer_with_sources(self) -> str:
#         """Format answer with source citations"""
#         sources_text = "\n\n📚 **Sources:**\n"
#         for i, source in enumerate(self.sources, 1):
#             sources_text += f"  {i}. {source['remedy_name']} (relevance: {source.get('score', 0):.2f})\n"
        
#         return f"{self.answer}{sources_text}"


# class RAGPipeline:
#     """
#     Complete RAG Pipeline
    
#     Connects:
#     - Retriever (vector search)
#     - Generator (LLM)
    
#     Provides:
#     - End-to-end question answering
#     - Source tracking
#     - Cost monitoring
#     """
    
#     def __init__(
#         self,
#         retriever,  # Your existing retriever
#         generator: Optional[LLMGenerator] = None,
#         api_key: Optional[str] = None,
#         model: str = "gpt-4o-mini",
#         top_k: int = 5
#     ):
#         """
#         Initialize RAG Pipeline
        
#         Args:
#             retriever: Your vector store retriever instance
#             generator: LLM generator (created if not provided)
#             api_key: OpenAI API key
#             model: Model to use
#             top_k: Number of chunks to retrieve
#         """
#         self.retriever = retriever
#         self.top_k = top_k
        
#         # Create generator if not provided
#         if generator is None:
#             self.generator = LLMGenerator(api_key=api_key, model=model)
#         else:
#             self.generator = generator
        
#         logger.info(f"✅ RAG Pipeline initialized with {model}")
    
#     def query(
#         self,
#         question: str,
#         top_k: Optional[int] = None,
#         filter_dict: Optional[Dict[str, Any]] = None
#     ) -> RAGResponse:
#         """
#         Execute full RAG pipeline
        
#         Args:
#             question: User's question
#             top_k: Number of chunks to retrieve
#             filter_dict: Optional metadata filters for retrieval
            
#         Returns:
#             RAGResponse with answer, sources, and stats
#         """
#         k = top_k if top_k is not None else self.top_k
        
#         logger.info(f"\n{'='*60}")
#         logger.info(f"🔍 RAG Query: {question}")
#         logger.info(f"{'='*60}")
        
#         # Step 1: Retrieve relevant chunks
#         logger.info("\n📥 Step 1: Retrieving relevant chunks...")
#         retrieved_chunks = self._retrieve(question, k, filter_dict)
        
#         if not retrieved_chunks:
#             logger.warning("⚠️ No relevant chunks found!")
#             return RAGResponse(
#                 query=question,
#                 answer="I couldn't find relevant information in the knowledge base to answer your question.",
#                 sources=[],
#                 retrieved_chunks=[],
#                 model=self.generator.model,
#                 total_tokens=0,
#                 cost=0.0,
#                 retrieval_scores=[]
#             )
        
#         logger.info(f"   Retrieved {len(retrieved_chunks)} chunks")
        
#         # Step 2: Generate response
#         logger.info("\n🤖 Step 2: Generating response...")
#         response = self.generator.generate(question, retrieved_chunks)
        
#         # Build RAG response
#         retrieval_scores = [
#             chunk.get("score", 0.0) for chunk in retrieved_chunks
#         ]
        
#         rag_response = RAGResponse(
#             query=question,
#             answer=response.answer,
#             sources=response.sources,
#             retrieved_chunks=retrieved_chunks,
#             model=response.model,
#             total_tokens=response.total_tokens,
#             cost=response.cost,
#             retrieval_scores=retrieval_scores
#         )
        
#         logger.info(f"\n✅ RAG Pipeline complete!")
#         logger.info(f"   Tokens: {response.total_tokens}")
#         logger.info(f"   Cost: ${response.cost:.6f}")
        
#         return rag_response
    
#     def _retrieve(
#         self,
#         query: str,
#         k: int,
#         filter_dict: Optional[Dict[str, Any]] = None
#     ) -> List[Dict[str, Any]]:
#         """
#         Retrieve relevant chunks from vector store
        
#         Handles different retriever interfaces
#         """
#         try:
#             # Try different retriever interfaces
#             if hasattr(self.retriever, 'retrieve'):
#                 # RetrievedContext interface
#                 result = self.retriever.retrieve(query, top_k=k, filter_dict=filter_dict)
#                 # Convert to list of dicts
#                 if hasattr(result, 'chunks'):
#                     return [
#                         {
#                             "content": chunk.content,
#                             "metadata": chunk.metadata,
#                             "score": chunk.score,
#                             "id": chunk.chunk_id
#                         }
#                         for chunk in result.chunks
#                     ]
#                 return result
            
#             elif hasattr(self.retriever, 'similarity_search_by_text'):
#                 # Direct ChromaDB store interface
#                 results = self.retriever.similarity_search_by_text(
#                     query_text=query,
#                     k=k,
#                     filter_dict=filter_dict
#                 )
#                 return [
#                     {
#                         "content": r.content,
#                         "metadata": r.metadata,
#                         "score": r.score,
#                         "id": r.chunk_id
#                     }
#                     for r in results
#                 ]
            
#             elif hasattr(self.retriever, 'search'):
#                 # Generic search interface
#                 return self.retriever.search(query, k=k)
            
#             else:
#                 raise ValueError("Retriever must have 'retrieve', 'similarity_search_by_text', or 'search' method")
                
#         except Exception as e:
#             logger.error(f"❌ Retrieval failed: {e}")
#             raise
    
#     def query_stream(
#         self,
#         question: str,
#         top_k: Optional[int] = None,
#         callback: callable = None
#     ):
#         """
#         Execute RAG pipeline with streaming response
        
#         Args:
#             question: User's question
#             top_k: Number of chunks
#             callback: Function called for each text chunk
            
#         Yields:
#             Text chunks as they're generated
#         """
#         k = top_k if top_k is not None else self.top_k
        
#         # Retrieve
#         retrieved_chunks = self._retrieve(question, k)
        
#         if not retrieved_chunks:
#             yield "I couldn't find relevant information to answer your question."
#             return
        
#         # Stream generation
#         for chunk in self.generator.generate_with_streaming(
#             question, retrieved_chunks, callback
#         ):
#             yield chunk


# class SimpleRAGPipeline:
#     """
#     Simplified RAG Pipeline for testing without retriever
#     Uses mock retrieval for demonstration
#     """
    
#     def __init__(
#         self,
#         api_key: Optional[str] = None,
#         model: str = "gpt-4o-mini"
#     ):
#         self.generator = LLMGenerator(api_key=api_key, model=model)
    
#     def query_with_context(
#         self,
#         question: str,
#         context_chunks: List[Dict[str, Any]]
#     ) -> GeneratedResponse:
#         """
#         Generate response with provided context
        
#         Args:
#             question: User's question
#             context_chunks: Pre-retrieved context chunks
            
#         Returns:
#             GeneratedResponse
#         """
#         return self.generator.generate(question, context_chunks)