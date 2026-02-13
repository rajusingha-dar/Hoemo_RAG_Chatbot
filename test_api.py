"""
Test Client for HomeoRAG Retrieval API

Usage:
    # Test basic search
    uv run python test_api.py --search "stomach pain"
    
    # Test reranked search
    uv run python test_api.py --search "stomach pain" --rerank
    
    # Test hybrid search
    uv run python test_api.py --search "stomach pain" --hybrid
    
    # Health check
    uv run python test_api.py --health

Author: HomeoRAG Team
"""

import argparse
import json
import requests
from typing import Optional


BASE_URL = "http://localhost:8080"


def health_check() -> dict:
    """Check API health."""
    response = requests.get(f"{BASE_URL}/health")
    return response.json()


def get_stats() -> dict:
    """Get collection stats."""
    response = requests.get(f"{BASE_URL}/stats")
    return response.json()


def search(query: str, 
           top_k: int = 5,
           section_filter: Optional[str] = None,
           rerank: bool = False,
           hybrid: bool = False) -> dict:
    """
    Run a search query.
    
    Args:
        query: Search query
        top_k: Number of results
        section_filter: Filter by section
        rerank: Use reranking
        hybrid: Use hybrid search
    """
    # Select endpoint
    if hybrid:
        endpoint = f"{BASE_URL}/search/hybrid"
    elif rerank:
        endpoint = f"{BASE_URL}/search/rerank"
    else:
        endpoint = f"{BASE_URL}/search"
    
    # Build request
    payload = {
        "query": query,
        "top_k": top_k
    }
    if section_filter:
        payload["section_filter"] = section_filter
    
    # Make request
    response = requests.post(endpoint, json=payload)
    return response.json()


def print_results(response: dict) -> None:
    """Pretty print search results."""
    print("\n" + "=" * 70)
    print(f"🔍 Query: {response.get('query', 'N/A')}")
    print(f"📊 Results: {response.get('total_results', 0)}")
    print(f"⏱️ Time: {response.get('search_time_ms', 0):.1f}ms")
    print(f"🔄 Reranking: {'Yes' if response.get('reranking_applied') else 'No'}")
    print("=" * 70)
    
    for result in response.get("results", []):
        print(f"\n[{result.get('rank', '?')}] {result.get('remedy_name', 'Unknown')}")
        print(f"    Section: {result.get('section', 'N/A')}")
        
        # Scores
        scores = []
        if result.get('similarity'):
            scores.append(f"Similarity: {result['similarity']:.3f}")
        if result.get('rerank_score'):
            scores.append(f"Rerank: {result['rerank_score']:.3f}")
        if result.get('hybrid_score'):
            scores.append(f"Hybrid: {result['hybrid_score']:.3f}")
        print(f"    {' | '.join(scores)}")
        
        # Text preview
        text = result.get('text', '')[:200]
        print(f"    Text: {text}...")


def main():
    parser = argparse.ArgumentParser(description="HomeoRAG API Test Client")
    
    parser.add_argument("--search", type=str, help="Search query")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results")
    parser.add_argument("--section", type=str, help="Section filter")
    parser.add_argument("--rerank", action="store_true", help="Use reranking")
    parser.add_argument("--hybrid", action="store_true", help="Use hybrid search")
    parser.add_argument("--health", action="store_true", help="Health check")
    parser.add_argument("--stats", action="store_true", help="Get stats")
    
    args = parser.parse_args()
    
    try:
        if args.health:
            result = health_check()
            print("\n🏥 Health Check:")
            print(json.dumps(result, indent=2))
        
        elif args.stats:
            result = get_stats()
            print("\n📊 Collection Stats:")
            print(json.dumps(result, indent=2))
        
        elif args.search:
            result = search(
                query=args.search,
                top_k=args.top_k,
                section_filter=args.section,
                rerank=args.rerank,
                hybrid=args.hybrid
            )
            print_results(result)
        
        else:
            # Default: run a sample search
            print("Running sample search: 'burning stomach pain after eating'")
            result = search("burning stomach pain after eating", top_k=5)
            print_results(result)
            
    except requests.exceptions.ConnectionError:
        print("\n❌ Cannot connect to API server")
        print("   Make sure the server is running:")
        print("   uv run python -m src.retrieval.retrieval_api")


if __name__ == "__main__":
    main()