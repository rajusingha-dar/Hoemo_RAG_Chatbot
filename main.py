"""
Main entry point for HomeoRAG Pipeline

Complete pipeline: Load → Preprocess → Chunk → Embed → Store

Usage:
    # Full pipeline (preprocess + chunk + embed)
    uv run python -m src.main
    
    # Skip embedding (just preprocess and chunk)
    uv run python -m src.main --skip-embedding
    
    # Force reprocess everything
    uv run python -m src.main --force-all
    
    # Reset vector store and re-embed
    uv run python -m src.main --reset-vectorstore
    
    # Search test
    uv run python -m src.main --search "stomach pain after eating"

Author: HomeoRAG Team
"""

import sys
import argparse
from pathlib import Path

from src.pipeline.ingestion_pipeline import IngestionPipeline


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="HomeoRAG Ingestion Pipeline")
    
    parser.add_argument("--force-reprocess", action="store_true",
                        help="Force reprocessing of raw data")
    parser.add_argument("--force-rechunk", action="store_true",
                        help="Force rechunking of remedies")
    parser.add_argument("--force-all", action="store_true",
                        help="Force full reprocess (preprocess + chunk + embed)")
    parser.add_argument("--skip-embedding", action="store_true",
                        help="Skip embedding generation and vector store")
    parser.add_argument("--reset-vectorstore", action="store_true",
                        help="Reset vector store before adding embeddings")
    parser.add_argument("--chunk-size", type=int, default=512,
                        help="Chunk size in characters (default: 512)")
    parser.add_argument("--search", type=str, default=None,
                        help="Run a test search query")
    
    return parser.parse_args()


def run_ingestion(args) -> tuple:
    """Run the ingestion pipeline (preprocess + chunk)."""
    
    pipeline = IngestionPipeline(
        chunk_size=args.chunk_size,
        chunk_overlap=50,
        min_chunk_size=50
    )
    
    force_reprocess = args.force_reprocess or args.force_all
    force_rechunk = args.force_rechunk or args.force_all
    
    remedies, chunks = pipeline.run(
        force_reprocess=force_reprocess,
        force_rechunk=force_rechunk
    )
    
    return remedies, chunks


def run_embedding(chunks: list, reset: bool = False) -> dict:
    """Run the embedding and vector store pipeline."""
    
    from src.vectorstore.vectorstore import VectorStorePipeline, ChromaConfig
    
    # Configure ChromaDB
    config = ChromaConfig(
        mode="docker",
        host="localhost",
        port=8000,
        collection_name="homeo_remedies"
    )
    
    # Initialize pipeline
    pipeline = VectorStorePipeline(
        chroma_config=config,
        embedding_model="text-embedding-3-small"
    )
    
    # Convert Chunk objects to dicts
    chunks_dict = [c.to_dict() if hasattr(c, 'to_dict') else c for c in chunks]
    
    # Run embedding pipeline
    chunks_added, stats = pipeline.run(
        chunks=chunks_dict,
        reset_collection=reset
    )
    
    return {
        "chunks_added": chunks_added,
        "stats": stats,
        "pipeline": pipeline  # Return for search testing
    }


def run_search(query: str, pipeline=None):
    """Run a test search."""
    
    if pipeline is None:
        from src.vectorstore.vectorstore import VectorStorePipeline, ChromaConfig
        
        config = ChromaConfig(
            mode="docker",
            host="localhost", 
            port=8000,
            collection_name="homeo_remedies"
        )
        pipeline = VectorStorePipeline(chroma_config=config)
    
    print("\n" + "=" * 60)
    print(f"🔍 Search: '{query}'")
    print("=" * 60)
    
    results = pipeline.search(query, n_results=5)
    
    if not results:
        print("No results found.")
        return
    
    for i, result in enumerate(results, 1):
        print(f"\n[{i}] {result['metadata'].get('remedy_name', 'Unknown')}")
        print(f"    Section: {result['metadata'].get('section', 'N/A')}")
        print(f"    Similarity: {result['similarity']:.3f}")
        print(f"    Text: {result['document'][:200]}...")


def main():
    args = parse_args()
    
    # If just searching, skip ingestion
    if args.search and not args.force_all:
        run_search(args.search)
        return
    
    # =========================================================================
    # PHASE 1 & 2: PREPROCESSING + CHUNKING
    # =========================================================================
    remedies, chunks = run_ingestion(args)
    
    # =========================================================================
    # DISPLAY PREPROCESSING RESULTS
    # =========================================================================
    print("\n" + "=" * 60)
    print("🔬 Sample Remedy:")
    print("=" * 60)
    
    if remedies:
        first_remedy = remedies[0]
        print(f"Name: {first_remedy.name}")
        print(f"ID: {first_remedy.id}")
        print(f"Synonyms: {', '.join(first_remedy.synonyms) if first_remedy.synonyms else 'None'}")
        print(f"Sections: {', '.join(first_remedy.sections.keys()) if first_remedy.sections else 'None'}")
    
    print("\n" + "=" * 60)
    print("📦 Sample Chunk:")
    print("=" * 60)
    
    if chunks:
        sample = chunks[0]
        print(f"ID: {sample.chunk_id}")
        print(f"Remedy: {sample.remedy_name}")
        print(f"Section: {sample.section}")
        print(f"Size: {sample.char_count} chars | {sample.word_count} words")
        print("-" * 40)
        print(sample.text[:300] + "..." if len(sample.text) > 300 else sample.text)
    
    # =========================================================================
    # PHASE 3: EMBEDDING + VECTOR STORE
    # =========================================================================
    embedding_result = None
    
    if not args.skip_embedding:
        try:
            reset = args.reset_vectorstore or args.force_all
            embedding_result = run_embedding(chunks, reset=reset)
            
        except ImportError as e:
            print(f"\n⚠️ Embedding skipped: {e}")
            print("   Install with: uv add openai chromadb python-dotenv")
            
        except ConnectionError as e:
            print(f"\n⚠️ Vector store connection failed: {e}")
            print("   Start ChromaDB with: docker-compose up -d")
            
        except Exception as e:
            print(f"\n⚠️ Embedding failed: {e}")
    else:
        print("\n⏭️ Embedding skipped (--skip-embedding)")
    
    # =========================================================================
    # STATISTICS
    # =========================================================================
    print("\n" + "=" * 60)
    print("📊 Pipeline Statistics:")
    print("=" * 60)
    print(f"Total remedies: {len(remedies)}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Avg chunks per remedy: {len(chunks) / len(remedies):.1f}")
    
    if chunks:
        char_counts = [c.char_count for c in chunks]
        print(f"Chunk size range: {min(char_counts)} - {max(char_counts)} chars")
    
    if embedding_result:
        print(f"\nVector Store:")
        print(f"   Chunks embedded: {embedding_result['chunks_added']}")
        print(f"   Collection size: {embedding_result['stats']['total_documents']}")
    
    # =========================================================================
    # OUTPUT FILES
    # =========================================================================
    print("\n" + "=" * 60)
    print("📁 Output Files:")
    print("=" * 60)
    print("   data/preprocessed_remedies.json  - Preprocessed remedies")
    print("   data/cleaned_text.txt            - Human-readable text")
    print("   data/remedies_summary.csv        - Remedy summary")
    print("   data/chunks.json                 - All chunks")
    print("   data/chunks_readable.txt         - Human-readable chunks")
    print("   data/chunks_summary.csv          - Chunk summary")
    if embedding_result and embedding_result['chunks_added'] > 0:
        print("   ChromaDB (Docker)                - Vector embeddings ✅")
    
    # =========================================================================
    # TEST SEARCH
    # =========================================================================
    if args.search and embedding_result:
        run_search(args.search, embedding_result.get('pipeline'))


if __name__ == "__main__":
    main()