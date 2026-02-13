"""
Test Reranking and RAGAS Evaluation
Works with src/ folder structure

Usage (run from project root, not scripts folder):
    python scripts/test_reranking_evaluation.py --rerank
    python scripts/test_reranking_evaluation.py --ragas
    python scripts/test_reranking_evaluation.py --all
"""

import sys
from pathlib import Path

# Add project root to path (handles running from scripts/ or project root)
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "scripts" else SCRIPT_DIR
sys.path.insert(0, str(PROJECT_ROOT))


def test_reranking():
    """Test the reranking module."""
    
    print("\n" + "=" * 60)
    print("🔄 Testing Reranking Module")
    print("=" * 60)
    
    try:
        # Import from src.reranking
        from src.reranking.reranking import CrossEncoderReranker, RerankerConfig
        
        print("\n1️⃣ Loading reranker model...")
        config = RerankerConfig(
            model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
            top_k=3
        )
        reranker = CrossEncoderReranker(config)
        print("   ✅ Reranker loaded")
        
        # Test data
        query = "What remedies help with anxiety?"
        documents = [
            {"id": "1", "content": "BELLADONNA: Violent headache with throbbing.", "similarity": 0.45},
            {"id": "2", "content": "ACONITUM: Great fear and anxiety with restlessness.", "similarity": 0.42},
            {"id": "3", "content": "ARSENICUM: Anguish, restlessness, fear of death.", "similarity": 0.40},
            {"id": "4", "content": "BRYONIA: Headache worse from motion.", "similarity": 0.38},
        ]
        
        print(f"\n2️⃣ Testing reranking...")
        print(f"   Query: {query}")
        print(f"   Documents: {len(documents)}")
        
        print("\n   BEFORE (embedding similarity):")
        for doc in documents:
            print(f"      {doc['id']}: {doc['similarity']:.2%}")
        
        reranked, stats = reranker.rerank_with_details(query, documents, top_k=3)
        
        print("\n   AFTER (cross-encoder):")
        for doc in reranked:
            orig = doc.get('original_score', doc.get('similarity', 0))
            new = doc.get('rerank_score', 0)
            print(f"      {doc['id']}: {new:.2%} (was {orig:.2%})")
        
        print(f"\n   ⏱️ Reranking time: {stats['time_seconds']*1000:.0f}ms")
        
        print("\n✅ Reranking test passed!")
        return True
        
    except ImportError as e:
        print(f"\n❌ Import error: {e}")
        print("\n   Possible fixes:")
        print("   1. Run from project root: python scripts/test_reranking_evaluation.py")
        print("   2. Install sentence-transformers: pip install sentence-transformers")
        print("   3. Check if src/reranking/reranking.py exists")
        return False
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_ragas():
    """Test the RAGAS evaluation module."""
    
    print("\n" + "=" * 60)
    print("📊 Testing RAGAS Evaluation Module")
    print("=" * 60)
    
    try:
        from src.evaluation.evaluation import RAGASEvaluator, EvaluationSample
        
        print("\n1️⃣ Initializing evaluator...")
        evaluator = RAGASEvaluator(model="gpt-4o-mini")
        print("   ✅ Evaluator initialized")
        
        # Test sample
        sample = EvaluationSample(
            question="What are the symptoms of Arsenicum Album?",
            answer="Arsenicum Album is characterized by great anguish and restlessness. Patients have fear of death and fear of being left alone. They change place continually due to anxiety.",
            contexts=[
                "ARSENICUM ALBUM: Great anguish and restlessness. Changes place continually. Fear of death, of being left alone. Despair drives from place to place.",
                "ARSENICUM: Burning pains relieved by heat. Worse at midnight. Fastidious personality."
            ],
            ground_truth="Arsenicum Album has mental symptoms of anguish, restlessness, and fear of death."
        )
        
        print(f"\n2️⃣ Evaluating sample...")
        print(f"   Question: {sample.question[:50]}...")
        
        result = evaluator.evaluate_sample(sample, sample_id=0)
        
        print(f"\n📊 Results:")
        print(f"   Faithfulness:       {result.faithfulness:.2f}")
        print(f"   Answer Relevancy:   {result.answer_relevancy:.2f}")
        print(f"   Context Precision:  {result.context_precision:.2f}")
        print(f"   Context Recall:     {result.context_recall:.2f}")
        print(f"   ─────────────────────────")
        print(f"   RAGAS Score:        {result.ragas_score:.2f}")
        print(f"   Time: {result.evaluation_time_ms:.0f}ms")
        
        print("\n✅ RAGAS evaluation test passed!")
        return True
        
    except ImportError as e:
        print(f"\n❌ Import error: {e}")
        print("   Check if src/evaluation/evaluation.py exists")
        return False
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_pipeline_with_reranking():
    """Test full pipeline with reranking."""
    
    print("\n" + "=" * 60)
    print("🔗 Testing Full Pipeline with Reranking")
    print("=" * 60)
    
    try:
        from src.config import OPENAI_API_KEY
        from src.vectorstore.vectorstore import ChromaVectorStore, ChromaConfig
        from src.embeddings.embeddings import OpenAIEmbeddingGenerator
        from src.reranking.reranking import CrossEncoderReranker, RerankerConfig
        
        print("\n1️⃣ Connecting to ChromaDB...")
        config = ChromaConfig(mode="docker", host="localhost", port=8000)
        store = ChromaVectorStore(config)
        store.get_or_create_collection()
        stats = store.get_collection_stats()
        print(f"   ✅ Collection: {stats['total_documents']} documents")
        
        print("\n2️⃣ Initializing embedder...")
        embedder = OpenAIEmbeddingGenerator()
        print("   ✅ Embedder ready")
        
        print("\n3️⃣ Initializing reranker...")
        reranker_config = RerankerConfig(top_k=5, initial_k=15)
        reranker = CrossEncoderReranker(reranker_config)
        print("   ✅ Reranker ready")
        
        # Test query
        query = "What remedies help with anxiety and fear?"
        print(f"\n4️⃣ Testing query: {query}")
        
        # Retrieve
        print("\n   📥 Retrieving (top 15)...")
        results = store.search_by_text(
            query_text=query,
            embedding_generator=embedder,
            n_results=15
        )
        print(f"   Found {len(results)} results")
        
        print("\n   BEFORE Reranking (top 5):")
        for i, r in enumerate(results[:5], 1):
            name = r.get("metadata", {}).get("remedy_name", "Unknown")
            score = r.get("similarity", 0)
            print(f"      {i}. {name}: {score:.1%}")
        
        # Rerank
        print("\n   🔄 Reranking...")
        reranked = reranker.rerank(query, results, top_k=5)
        
        print("\n   AFTER Reranking (top 5):")
        for i, r in enumerate(reranked, 1):
            name = r.get("metadata", {}).get("remedy_name", "Unknown")
            new_score = r.get("rerank_score", 0)
            orig_score = r.get("original_score", r.get("similarity", 0))
            print(f"      {i}. {name}: {new_score:.1%} (was {orig_score:.1%})")
        
        print("\n✅ Pipeline with reranking test passed!")
        return True
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Test Reranking and RAGAS")
    parser.add_argument("--rerank", action="store_true", help="Test reranking only")
    parser.add_argument("--ragas", action="store_true", help="Test RAGAS only")
    parser.add_argument("--pipeline", action="store_true", help="Test full pipeline with reranking")
    parser.add_argument("--all", action="store_true", help="Run all tests")
    
    args = parser.parse_args()
    
    # Default to rerank if no args
    if not any([args.rerank, args.ragas, args.pipeline, args.all]):
        args.rerank = True
    
    results = {}
    
    if args.rerank or args.all:
        results["reranking"] = test_reranking()
    
    if args.ragas or args.all:
        results["ragas"] = test_ragas()
    
    if args.pipeline or args.all:
        results["pipeline"] = test_pipeline_with_reranking()
    
    # Summary
    print("\n" + "=" * 60)
    print("📋 TEST SUMMARY")
    print("=" * 60)
    
    for test, passed in results.items():
        status = "✅ Passed" if passed else "❌ Failed"
        print(f"   {test}: {status}")
    
    if all(results.values()):
        print("\n🎉 All tests passed!")
    else:
        print("\n⚠️ Some tests failed. Check errors above.")


if __name__ == "__main__":
    main()