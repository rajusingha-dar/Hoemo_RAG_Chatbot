"""
Test Complete RAG Pipeline
Verifies end-to-end: Retrieval → Generation

Usage:
    python test_rag_pipeline.py
"""

import sys
from pathlib import Path

# from src.embeddings.embeddings import OpenAIEmbeddingGenerator
# from src.vectorstore.vectorstore import ChromaVectorStore

# Add project root to path
# PROJECT_ROOT = Path(__file__).resolve().parent
# sys.path.insert(0, str(PROJECT_ROOT))

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_PATH))



def test_components():
    """Test each component individually."""
    
    print("=" * 60)
    print("🧪 Testing RAG Pipeline Components")
    print("=" * 60)
    
    results = {}
    
    # Test 1: Config
    print("\n1️⃣ Testing Configuration...")
    try:
        from config import OPENAI_API_KEY, LLM_CONFIG, RETRIEVAL_CONFIG
        
        if OPENAI_API_KEY:
            print(f"   ✅ API Key: {OPENAI_API_KEY[:8]}...{OPENAI_API_KEY[-4:]}")
        else:
            print("   ❌ API Key not found!")
            results["config"] = False
            return results
        
        print(f"   ✅ LLM Model: {LLM_CONFIG['model']}")
        print(f"   ✅ Top-K: {RETRIEVAL_CONFIG['top_k']}")
        results["config"] = True
    except Exception as e:
        print(f"   ❌ Config error: {e}")
        results["config"] = False
        return results
    
    # Test 2: Embeddings
    print("\n2️⃣ Testing Embedding Generator...")
    try:
        from embeddings import OpenAIEmbeddingGenerator
        
        embedder = OpenAIEmbeddingGenerator()
        test_embedding = embedder.generate_embedding("test query")
        print(f"   ✅ Embedding dimension: {len(test_embedding)}")
        results["embeddings"] = True
    except Exception as e:
        print(f"   ❌ Embedding error: {e}")
        results["embeddings"] = False
    
    # Test 3: Vector Store
    print("\n3️⃣ Testing Vector Store Connection...")
    try:
        from vectorstore import ChromaVectorStore, ChromaConfig
        
        config = ChromaConfig(mode="docker", host="localhost", port=8000)
        store = ChromaVectorStore(config)
        store.get_or_create_collection()
        
        stats = store.get_collection_stats()
        print(f"   ✅ Collection: {stats['collection_name']}")
        print(f"   ✅ Documents: {stats['total_documents']}")
        
        if stats['total_documents'] == 0:
            print("   ⚠️ Collection is empty! Run store_embeddings.py first")
            results["vectorstore"] = False
        else:
            results["vectorstore"] = True
    except Exception as e:
        print(f"   ❌ Vector store error: {e}")
        print("   💡 Make sure ChromaDB is running: docker start chromadb")
        results["vectorstore"] = False
    
    # Test 4: LLM
    print("\n4️⃣ Testing LLM Generation...")
    try:
        from openai import OpenAI
        
        client = OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=LLM_CONFIG["model"],
            messages=[{"role": "user", "content": "Say 'OK'"}],
            max_tokens=5
        )
        print(f"   ✅ LLM Response: {response.choices[0].message.content}")
        results["llm"] = True
    except Exception as e:
        print(f"   ❌ LLM error: {e}")
        results["llm"] = False
    
    return results


def test_full_pipeline():
    """Test the complete RAG pipeline."""
    
    print("\n" + "=" * 60)
    print("🧪 Testing Full RAG Pipeline")
    print("=" * 60)
    
    try:
        from rag_pipeline import HomeoRAGPipeline
        
        # Initialize pipeline
        print("\n📦 Initializing pipeline...")
        pipeline = HomeoRAGPipeline()
        
        # Test queries
        test_queries = [
            "What remedies help with anxiety and fear?",
            "What are the symptoms of Arsenicum Album?",
            "Which remedy is good for stomach pain after eating?"
        ]
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n{'='*60}")
            print(f"🧪 Test Query {i}: {query}")
            print(f"{'='*60}")
            
            response = pipeline.query(query, verbose=True)
            
            print(f"\n✅ Query {i} successful!")
            print(f"   Answer length: {len(response.answer)} chars")
            print(f"   Sources: {len(response.sources)}")
            print(f"   Cost: ${response.cost:.6f}")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Pipeline error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    
    print("\n" + "=" * 60)
    print("🏥 HomeoRAG - Pipeline Test Suite")
    print("=" * 60)
    
    # Test components
    component_results = test_components()
    
    # Check if all components pass
    all_passed = all(component_results.values())
    
    print("\n" + "-" * 60)
    print("📋 Component Test Summary")
    print("-" * 60)
    
    for component, passed in component_results.items():
        status = "✅ Passed" if passed else "❌ Failed"
        print(f"   {component}: {status}")
    
    if not all_passed:
        print("\n⚠️ Some components failed. Fix issues before running full pipeline test.")
        return
    
    # Test full pipeline
    pipeline_passed = test_full_pipeline()
    
    # Final summary
    print("\n" + "=" * 60)
    print("📋 FINAL TEST SUMMARY")
    print("=" * 60)
    
    print(f"\n   Components: {'✅ All Passed' if all_passed else '❌ Some Failed'}")
    print(f"   Pipeline: {'✅ Passed' if pipeline_passed else '❌ Failed'}")
    
    if all_passed and pipeline_passed:
        print("\n🎉 All tests passed! Your RAG pipeline is ready.")
        print("\nUsage:")
        print("   python rag_pipeline.py --interactive")
        print("   python rag_pipeline.py --query 'your question here'")
    else:
        print("\n⚠️ Some tests failed. Check the errors above.")


if __name__ == "__main__":
    main()