"""
ChromaDB Vector Store Module for HomeoRAG

Stores and retrieves embeddings using ChromaDB (Docker or persistent).

Features:
    - Docker-based ChromaDB integration
    - Persistent local storage option
    - Batch upsert operations
    - Semantic search with metadata filtering
    - Collection management

Author: HomeoRAG Team
"""

import os
from pathlib import Path
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass
import json

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

# ChromaDB
try:
    import chromadb
    from chromadb.config import Settings
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False
    print("⚠️ ChromaDB not installed. Run: uv add chromadb")


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class ChromaConfig:
    """Configuration for ChromaDB connection."""
    # Connection mode: "docker" or "persistent"
    mode: str = "docker"
    
    # Docker settings
    host: str = "localhost"
    port: int = 8000
    
    # Persistent settings
    persist_directory: str = "./data/chromadb"
    
    # Collection settings
    collection_name: str = "homeo_remedies"
    
    # Search settings
    default_n_results: int = 10


# =============================================================================
# CHROMA VECTOR STORE
# =============================================================================

class ChromaVectorStore:
    """
    Vector store using ChromaDB for semantic search.
    
    Supports:
        - Docker-based ChromaDB (recommended for development)
        - Persistent local storage
    """
    
    def __init__(self, config: Optional[ChromaConfig] = None):
        """
        Initialize the vector store.
        
        Args:
            config: ChromaDB configuration
        """
        if not CHROMADB_AVAILABLE:
            raise ImportError("ChromaDB not installed. Run: uv add chromadb")
        
        self.config = config or ChromaConfig()
        self.client = None
        self.collection = None
        
        self._connect()
    
    def _connect(self) -> None:
        """Connect to ChromaDB based on configuration."""
        
        if self.config.mode == "docker":
            print(f"🔌 Connecting to ChromaDB Docker at {self.config.host}:{self.config.port}...")
            try:
                self.client = chromadb.HttpClient(
                    host=self.config.host,
                    port=self.config.port
                )
                # Test connection
                self.client.heartbeat()
                print("✅ Connected to ChromaDB Docker")
            except Exception as e:
                raise ConnectionError(
                    f"Failed to connect to ChromaDB Docker. "
                    f"Make sure the container is running: docker start chromadb\n"
                    f"Error: {e}"
                )
        
        elif self.config.mode == "persistent":
            print(f"📁 Using persistent ChromaDB at {self.config.persist_directory}...")
            Path(self.config.persist_directory).mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(
                path=self.config.persist_directory
            )
            print("✅ Connected to persistent ChromaDB")
        
        else:
            raise ValueError(f"Unknown mode: {self.config.mode}. Use 'docker' or 'persistent'")
    
    def get_or_create_collection(self, 
                                  collection_name: Optional[str] = None,
                                  metadata: Optional[Dict] = None) -> Any:
        """
        Get or create a collection.
        
        Args:
            collection_name: Name of collection (default from config)
            metadata: Optional collection metadata
            
        Returns:
            ChromaDB collection
        """
        name = collection_name or self.config.collection_name
        
        # Default metadata
        if metadata is None:
            metadata = {
                "description": "HomeoRAG remedy embeddings",
                "hnsw:space": "cosine"  # Use cosine similarity
            }
        
        self.collection = self.client.get_or_create_collection(
            name=name,
            metadata=metadata
        )
        
        count = self.collection.count()
        print(f"📚 Collection '{name}': {count} documents")
        
        return self.collection
    
    def delete_collection(self, collection_name: Optional[str] = None) -> None:
        """Delete a collection."""
        name = collection_name or self.config.collection_name
        try:
            self.client.delete_collection(name)
            print(f"🗑️ Deleted collection: {name}")
        except Exception as e:
            print(f"⚠️ Could not delete collection: {e}")
    
    def add_chunks(self,
                   chunks: List[Dict],
                   embeddings: Optional[List[List[float]]] = None,
                   batch_size: int = 100) -> int:
        """
        Add chunks to the collection.
        
        Args:
            chunks: List of chunk dictionaries
            embeddings: Pre-computed embeddings (optional if chunks have 'embedding' field)
            batch_size: Batch size for upsert
            
        Returns:
            Number of chunks added
        """
        if self.collection is None:
            self.get_or_create_collection()
        
        print(f"📥 Adding {len(chunks)} chunks to collection...")
        
        total_added = 0
        
        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i:i + batch_size]
            
            # Prepare data for ChromaDB
            ids = []
            documents = []
            metadatas = []
            batch_embeddings = []
            
            for j, chunk in enumerate(batch_chunks):
                # ID
                chunk_id = chunk.get("chunk_id", f"chunk_{i + j}")
                ids.append(chunk_id)
                
                # Document text
                text = chunk.get("text", "")
                documents.append(text)
                
                # Metadata (exclude embedding and text)
                metadata = {
                    "remedy_id": chunk.get("remedy_id", ""),
                    "remedy_name": chunk.get("remedy_name", ""),
                    "section": chunk.get("section", ""),
                    "chunk_index": chunk.get("chunk_index", 0),
                    "char_count": chunk.get("char_count", 0),
                    "word_count": chunk.get("word_count", 0),
                }
                metadatas.append(metadata)
                
                # Embedding
                if embeddings:
                    batch_embeddings.append(embeddings[i + j])
                elif "embedding" in chunk:
                    batch_embeddings.append(chunk["embedding"])
            
            # Upsert to collection
            if batch_embeddings:
                self.collection.upsert(
                    ids=ids,
                    documents=documents,
                    metadatas=metadatas,
                    embeddings=batch_embeddings
                )
            else:
                # Let ChromaDB generate embeddings (requires embedding function)
                self.collection.upsert(
                    ids=ids,
                    documents=documents,
                    metadatas=metadatas
                )
            
            total_added += len(batch_chunks)
            print(f"   Added batch {i // batch_size + 1}: {total_added}/{len(chunks)}")
        
        print(f"✅ Added {total_added} chunks to collection")
        return total_added
    
    def search(self,
               query_embedding: List[float],
               n_results: int = 10,
               where: Optional[Dict] = None,
               where_document: Optional[Dict] = None) -> Dict:
        """
        Search for similar chunks.
        
        Args:
            query_embedding: Query embedding vector
            n_results: Number of results to return
            where: Metadata filter (e.g., {"section": "STOMACH"})
            where_document: Document content filter
            
        Returns:
            Search results with ids, documents, metadatas, distances
        """
        if self.collection is None:
            self.get_or_create_collection()
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where,
            where_document=where_document,
            include=["documents", "metadatas", "distances"]
        )
        
        return results
    
    def search_by_text(self,
                       query_text: str,
                       embedding_generator: Any,
                       n_results: int = 10,
                       where: Optional[Dict] = None) -> List[Dict]:
        """
        Search using text query (generates embedding automatically).
        
        Args:
            query_text: Text query
            embedding_generator: OpenAIEmbeddingGenerator instance
            n_results: Number of results
            where: Metadata filter
            
        Returns:
            List of result dictionaries
        """
        # Generate query embedding
        query_embedding = embedding_generator.generate_embedding(query_text)
        
        # Search
        results = self.search(
            query_embedding=query_embedding,
            n_results=n_results,
            where=where
        )
        
        # Format results
        formatted = []
        if results and results.get("ids") and results["ids"][0]:
            for i in range(len(results["ids"][0])):
                result = {
                    "id": results["ids"][0][i],
                    "document": results["documents"][0][i] if results.get("documents") else "",
                    "metadata": results["metadatas"][0][i] if results.get("metadatas") else {},
                    "distance": results["distances"][0][i] if results.get("distances") else 0,
                    "similarity": 1 - results["distances"][0][i] if results.get("distances") else 1
                }
                formatted.append(result)
        
        return formatted
    
    def get_collection_stats(self) -> Dict:
        """Get statistics about the collection."""
        if self.collection is None:
            self.get_or_create_collection()

        count = self.collection.count()
        sample = self.collection.peek(limit=1)

        # Safe ID extraction
        sample_ids = sample.get("ids", [])
        sample_id = sample_ids[0] if sample_ids and len(sample_ids) > 0 else None

        # Safe embedding check
        has_embeddings = False
        embeddings = sample.get("embeddings")

        if embeddings is not None:
            try:
                if len(embeddings) > 0 and len(embeddings[0]) > 0:
                    has_embeddings = True
            except Exception:
                has_embeddings = False

        return {
            "collection_name": self.config.collection_name,
            "total_documents": count,
            "sample_id": sample_id,
            "has_embeddings": has_embeddings,
        }

    
    # def get_collection_stats(self) -> Dict:
    #     """Get statistics about the collection."""
    #     if self.collection is None:
    #         self.get_or_create_collection()
        
    #     count = self.collection.count()
        
    #     # Get sample to check structure
    #     sample = self.collection.peek(limit=1)
        
    #     stats = {
    #         "collection_name": self.config.collection_name,
    #         "total_documents": count,
    #         "sample_id": sample["ids"][0] if sample["ids"] else None,
    #         "has_embeddings": len(sample.get("embeddings", [[]])[0]) > 0 if sample.get("embeddings") else False,
    #     }
        
    #     return stats


# =============================================================================
# VECTOR STORE PIPELINE
# =============================================================================

class VectorStorePipeline:
    """
    Complete pipeline for embedding and storing chunks.
    """
    
    def __init__(self,
                 chroma_config: Optional[ChromaConfig] = None,
                 embedding_model: str = "text-embedding-3-small"):
        """
        Initialize the pipeline.
        """
        from src.embeddings.embeddings import OpenAIEmbeddingGenerator, EmbeddingConfig
        
        self.chroma_config = chroma_config or ChromaConfig()
        self.vector_store = ChromaVectorStore(self.chroma_config)
        
        # Initialize embedding generator
        embedding_config = EmbeddingConfig(model=embedding_model)
        self.embedding_generator = OpenAIEmbeddingGenerator(embedding_config)
    
    def run(self, 
            chunks: List[Dict],
            reset_collection: bool = False) -> Tuple[int, Dict]:
        """
        Run the complete embedding and storage pipeline.
        
        Args:
            chunks: List of chunk dictionaries
            reset_collection: Whether to delete existing collection first
            
        Returns:
            Tuple of (chunks_added, stats)
        """
        print("\n" + "=" * 60)
        print("🚀 Starting Vector Store Pipeline")
        print("=" * 60)
        
        # Reset collection if requested
        if reset_collection:
            self.vector_store.delete_collection()
        
        # Get or create collection
        self.vector_store.get_or_create_collection()
        
        # Check if already populated
        current_count = self.vector_store.collection.count()
        if current_count > 0 and not reset_collection:
            print(f"ℹ️ Collection already has {current_count} documents")
            print("   Use reset_collection=True to replace")
            return 0, self.vector_store.get_collection_stats()
        
        # Generate embeddings
        print("\n" + "-" * 40)
        print("🔄 Generating Embeddings")
        print("-" * 40)
        
        texts = [chunk.get("text", "") for chunk in chunks]
        embeddings = self.embedding_generator.generate_embeddings_with_progress(texts)
        
        # Add to vector store
        print("\n" + "-" * 40)
        print("📥 Adding to Vector Store")
        print("-" * 40)
        
        chunks_added = self.vector_store.add_chunks(chunks, embeddings)
        
        # Get stats
        stats = self.vector_store.get_collection_stats()
        
        print("\n" + "=" * 60)
        print("✅ Vector Store Pipeline Complete!")
        print(f"   Chunks embedded: {chunks_added}")
        print(f"   Collection size: {stats['total_documents']}")
        print("=" * 60)
        
        return chunks_added, stats
    
    def search(self, 
               query: str, 
               n_results: int = 10,
               section_filter: Optional[str] = None) -> List[Dict]:
        """
        Search the vector store.
        
        Args:
            query: Search query text
            n_results: Number of results
            section_filter: Optional section filter (e.g., "STOMACH")
            
        Returns:
            List of search results
        """
        where = None
        if section_filter:
            where = {"section": section_filter}
        
        return self.vector_store.search_by_text(
            query_text=query,
            embedding_generator=self.embedding_generator,
            n_results=n_results,
            where=where
        )


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == "__main__":
    # Test connection
    config = ChromaConfig(mode="docker", host="localhost", port=8000)
    
    try:
        store = ChromaVectorStore(config)
        store.get_or_create_collection()
        
        stats = store.get_collection_stats()
        print(f"\nCollection stats: {stats}")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nMake sure ChromaDB Docker container is running:")
        print("  docker start chromadb")
        print("\nOr start a new container:")
        print("  docker run -d --name chromadb -p 8000:8000 chromadb/chroma:latest")