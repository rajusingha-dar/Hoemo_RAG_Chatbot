"""
Embeddings Module for HomeoRAG

Generates embeddings using OpenAI's embedding models and stores them in ChromaDB.

Features:
    - OpenAI embedding generation (text-embedding-3-small/large)
    - Batch processing for efficiency
    - Progress tracking
    - Error handling and retries

Author: HomeoRAG Team
"""

import os
import time
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import json

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

# OpenAI
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("⚠️ OpenAI not installed. Run: uv add openai")


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class EmbeddingConfig:
    """Configuration for embedding generation."""
    model: str = "text-embedding-3-small"  # or "text-embedding-3-large"
    dimension: int = 1536  # 1536 for small, 3072 for large
    batch_size: int = 100  # OpenAI allows up to 2048 inputs per request
    max_retries: int = 3
    retry_delay: float = 1.0


# =============================================================================
# EMBEDDING GENERATOR
# =============================================================================

class OpenAIEmbeddingGenerator:
    """
    Generates embeddings using OpenAI's API.
    """
    
    def __init__(self, config: Optional[EmbeddingConfig] = None):
        """
        Initialize the embedding generator.
        
        Args:
            config: Embedding configuration
        """
        if not OPENAI_AVAILABLE:
            raise ImportError("OpenAI package not installed. Run: uv add openai")
        
        self.config = config or EmbeddingConfig()
        
        # Initialize OpenAI client
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        
        self.client = OpenAI(api_key=api_key)
        print(f"✅ OpenAI client initialized with model: {self.config.model}")
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector as list of floats
        """
        response = self.client.embeddings.create(
            model=self.config.model,
            input=text
        )
        return response.data[0].embedding
    
    def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a batch of texts.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of embedding vectors
        """
        # Handle empty input
        if not texts:
            return []
        
        # OpenAI API call
        response = self.client.embeddings.create(
            model=self.config.model,
            input=texts
        )
        
        # Extract embeddings in order
        embeddings = [item.embedding for item in response.data]
        return embeddings
    
    def generate_embeddings_with_progress(self, 
                                          texts: List[str],
                                          show_progress: bool = True) -> List[List[float]]:
        """
        Generate embeddings for all texts with progress tracking.
        
        Args:
            texts: List of input texts
            show_progress: Whether to show progress
            
        Returns:
            List of embedding vectors
        """
        all_embeddings = []
        total_batches = (len(texts) + self.config.batch_size - 1) // self.config.batch_size
        
        if show_progress:
            print(f"🔄 Generating embeddings for {len(texts)} texts...")
            print(f"   Model: {self.config.model}")
            print(f"   Batch size: {self.config.batch_size}")
            print(f"   Total batches: {total_batches}")
        
        for i in range(0, len(texts), self.config.batch_size):
            batch = texts[i:i + self.config.batch_size]
            batch_num = i // self.config.batch_size + 1
            
            # Retry logic
            for attempt in range(self.config.max_retries):
                try:
                    embeddings = self.generate_embeddings_batch(batch)
                    all_embeddings.extend(embeddings)
                    
                    if show_progress:
                        print(f"   Batch {batch_num}/{total_batches} complete ({len(all_embeddings)}/{len(texts)})")
                    
                    break
                    
                except Exception as e:
                    if attempt < self.config.max_retries - 1:
                        print(f"   ⚠️ Batch {batch_num} failed, retrying... ({e})")
                        time.sleep(self.config.retry_delay * (attempt + 1))
                    else:
                        raise RuntimeError(f"Failed to generate embeddings after {self.config.max_retries} attempts: {e}")
            
            # Small delay to avoid rate limits
            if i + self.config.batch_size < len(texts):
                time.sleep(0.1)
        
        if show_progress:
            print(f"✅ Generated {len(all_embeddings)} embeddings")
        
        return all_embeddings


# =============================================================================
# CHUNK EMBEDDER
# =============================================================================

class ChunkEmbedder:
    """
    Embeds chunks and prepares them for vector store.
    """
    
    def __init__(self, 
                 embedding_generator: Optional[OpenAIEmbeddingGenerator] = None,
                 config: Optional[EmbeddingConfig] = None):
        """
        Initialize the chunk embedder.
        """
        self.generator = embedding_generator or OpenAIEmbeddingGenerator(config)
        self.config = self.generator.config
    
    def embed_chunks(self, chunks: List[Dict]) -> List[Dict]:
        """
        Generate embeddings for all chunks.
        
        Args:
            chunks: List of chunk dictionaries (must have 'text' field)
            
        Returns:
            List of chunks with 'embedding' field added
        """
        # Extract texts
        texts = [chunk.get("text", "") for chunk in chunks]
        
        # Generate embeddings
        embeddings = self.generator.generate_embeddings_with_progress(texts)
        
        # Add embeddings to chunks
        embedded_chunks = []
        for chunk, embedding in zip(chunks, embeddings):
            embedded_chunk = chunk.copy()
            embedded_chunk["embedding"] = embedding
            embedded_chunks.append(embedded_chunk)
        
        return embedded_chunks
    
    def save_embeddings(self, 
                        embedded_chunks: List[Dict], 
                        output_path: str) -> str:
        """
        Save embedded chunks to JSON file.
        
        Note: This creates a large file due to embedding vectors.
        Consider using vector store directly for production.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save with metadata
        output_data = {
            "metadata": {
                "total_chunks": len(embedded_chunks),
                "embedding_model": self.config.model,
                "embedding_dimension": self.config.dimension,
            },
            "chunks": embedded_chunks
        }
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f)
        
        file_size = output_path.stat().st_size / (1024 * 1024)
        print(f"💾 Saved embeddings to: {output_path} ({file_size:.1f} MB)")
        
        return str(output_path)


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == "__main__":
    # Test embedding generation
    generator = OpenAIEmbeddingGenerator()
    
    # Test single embedding
    test_text = "Burning pain in stomach, worse after eating."
    embedding = generator.generate_embedding(test_text)
    print(f"\nTest embedding dimension: {len(embedding)}")
    print(f"First 5 values: {embedding[:5]}")
    
    # Test batch embedding
    test_texts = [
        "Headache with vertigo",
        "Stomach pain after meals",
        "Skin eruptions with itching"
    ]
    embeddings = generator.generate_embeddings_batch(test_texts)
    print(f"\nBatch embeddings: {len(embeddings)} vectors")