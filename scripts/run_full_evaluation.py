"""
Full RAGAS Evaluation for HomeoRAG

Compares RAG quality with and without reranking using RAGAS metrics.

Usage:
    python scripts/run_full_evaluation.py
    python scripts/run_full_evaluation.py --save results/eval_report.json

Metrics evaluated:
- Faithfulness: Is answer grounded in context?
- Answer Relevancy: Does answer address the question?
- Context Precision: Are retrieved chunks relevant?
- Context Recall: Did we get all needed info?
"""

import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any

# Add project root to path
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "scripts" else SCRIPT_DIR
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv()


# =============================================================================
# TEST DATASET
# =============================================================================

TEST_QUESTIONS = [
    {
        "question": "What are the mental symptoms of Arsenicum Album?",
        "ground_truth": "Arsenicum Album has great anguish and restlessness, fear of death, fear of being left alone, despair, and changes place continually. Worse at midnight."
    },
    {
        "question": "What remedies help with anxiety and fear?",
        "ground_truth": "Aconitum Napellus for sudden fear and panic with restlessness, Arsenicum Album for anxious restlessness with fear of death, Argentum Nitricum for anticipatory anxiety."
    },
    {
        "question": "What are the stomach symptoms of Nux Vomica?",
        "ground_truth": "Nux Vomica has sour taste, nausea in morning, weight and pain in stomach after eating, flatulence. Worse from coffee, tobacco, alcohol. Better from rest."
    },
    {
        "question": "Which remedy is indicated for headache with vertigo?",
        "ground_truth": "Gelsemium for dull heavy headache with vertigo spreading from occiput, drowsiness. Bryonia for bursting headache worse from motion."
    },
    {
        "question": "What are the skin symptoms of Sulphur?",
        "ground_truth": "Sulphur has dry, scaly, unhealthy skin, itching worse from heat of bed, burning sensations, and various eruptions. Aversion to washing."
    },
    {
        "question": "What helps with insomnia and sleeplessness?",
        "ground_truth": "Coffea Cruda for sleeplessness from mental activity and excitement. Nux Vomica for waking at 3 AM. Passiflora for restless sleep with worry."
    },
    {
        "question": "What are the respiratory symptoms of Phosphorus?",
        "ground_truth": "Phosphorus has cough worse from cold air, talking, laughing. Tightness in chest. Desire for cold drinks. Worse lying on left side."
    },
    {
        "question": "Which remedy is good for burning pains relieved by heat?",
        "ground_truth": "Arsenicum Album has burning pains that are paradoxically relieved by heat. The patient wants warm applications despite the burning sensation."
    },
]


# =============================================================================
# EVALUATION FUNCTIONS
# =============================================================================

def run_rag_query(question: str, pipeline: dict, use_reranking: bool, top_k: int = 5):
    """Run a single RAG query and return results."""
    from src.config import LLM_CONFIG
    
    # Retrieve
    initial_k = 15 if use_reranking else top_k
    results = pipeline["vector_store"].search_by_text(
        query_text=question,
        embedding_generator=pipeline["embedder"],
        n_results=initial_k
    )
    
    # Rerank
    if use_reranking:
        results = pipeline["reranker"].rerank(question, results, top_k=top_k)
    else:
        results = results[:top_k]
    
    if not results:
        return "", []
    
    # Build prompt
    context_parts = []
    for i, r in enumerate(results, 1):
        remedy = r.get("metadata", {}).get("remedy_name", "Unknown")
        section = r.get("metadata", {}).get("section", "")
        content = r.get("document", r.get("content", ""))
        context_parts.append(f"[{remedy} - {section}]\n{content}")
    
    context_text = "\n\n".join(context_parts)
    
    system_prompt = "You are a homeopathy assistant. Answer based ONLY on the provided context."
    user_prompt = f"CONTEXT:\n{context_text}\n\nQUESTION: {question}"
    
    # Generate
    response = pipeline["llm_client"].chat.completions.create(
        model=LLM_CONFIG["model"],
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.3,
        max_tokens=800
    )
    
    answer = response.choices[0].message.content
    contexts = [r.get("document", r.get("content", "")) for r in results]
    
    return answer, contexts


def evaluate_sample(evaluator, question: str, answer: str, contexts: List[str], ground_truth: str):
    """Evaluate a single sample with RAGAS metrics."""
    from src.evaluation.evaluation import EvaluationSample
    
    sample = EvaluationSample(
        question=question,
        answer=answer,
        contexts=contexts,
        ground_truth=ground_truth
    )
    
    return evaluator.evaluate_sample(sample)


def run_evaluation(pipeline: dict, evaluator, test_questions: List[dict], use_reranking: bool, verbose: bool = True):
    """Run evaluation on all test questions."""
    mode = "WITH Reranking" if use_reranking else "WITHOUT Reranking"
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"📊 Evaluation: {mode}")
        print(f"{'='*70}")
    
    results = []
    total_start = time.time()
    
    for i, item in enumerate(test_questions):
        question = item["question"]
        ground_truth = item["ground_truth"]
        
        if verbose:
            print(f"\n📝 [{i+1}/{len(test_questions)}] {question[:50]}...")
        
        # Run RAG
        start = time.time()
        answer, contexts = run_rag_query(question, pipeline, use_reranking)
        rag_time = (time.time() - start) * 1000
        
        if not answer:
            if verbose:
                print(f"   ⚠️ No answer generated")
            continue
        
        # Evaluate
        start = time.time()
        result = evaluate_sample(evaluator, question, answer, contexts, ground_truth)
        eval_time = (time.time() - start) * 1000
        
        result_dict = {
            "question": question,
            "faithfulness": result.faithfulness,
            "answer_relevancy": result.answer_relevancy,
            "context_precision": result.context_precision,
            "context_recall": result.context_recall,
            "ragas_score": result.ragas_score,
            "rag_time_ms": rag_time,
            "eval_time_ms": eval_time
        }
        results.append(result_dict)
        
        if verbose:
            print(f"   Faithfulness: {result.faithfulness:.2f} | Relevancy: {result.answer_relevancy:.2f} | "
                  f"Precision: {result.context_precision:.2f} | Recall: {result.context_recall:.2f} | "
                  f"RAGAS: {result.ragas_score:.2f}")
    
    total_time = time.time() - total_start
    
    # Calculate averages
    if results:
        avg = {
            "faithfulness": sum(r["faithfulness"] for r in results) / len(results),
            "answer_relevancy": sum(r["answer_relevancy"] for r in results) / len(results),
            "context_precision": sum(r["context_precision"] for r in results) / len(results),
            "context_recall": sum(r["context_recall"] for r in results) / len(results),
            "ragas_score": sum(r["ragas_score"] for r in results) / len(results),
        }
    else:
        avg = {"faithfulness": 0, "answer_relevancy": 0, "context_precision": 0, "context_recall": 0, "ragas_score": 0}
    
    return {
        "mode": mode,
        "use_reranking": use_reranking,
        "num_samples": len(results),
        "total_time_seconds": total_time,
        "averages": avg,
        "results": results
    }


def print_comparison(eval_without: dict, eval_with: dict):
    """Print side-by-side comparison."""
    print("\n" + "=" * 70)
    print("📊 COMPARISON: With vs Without Reranking")
    print("=" * 70)
    
    print(f"\n{'Metric':<25} {'Without Reranking':>18} {'With Reranking':>18} {'Difference':>12}")
    print("-" * 73)
    
    metrics = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "ragas_score"]
    
    for metric in metrics:
        without = eval_without["averages"][metric]
        with_r = eval_with["averages"][metric]
        diff = with_r - without
        diff_str = f"+{diff:.2f}" if diff > 0 else f"{diff:.2f}"
        
        indicator = "✅" if diff > 0.05 else "⚠️" if diff < -0.05 else "➖"
        
        print(f"{metric:<25} {without:>18.2f} {with_r:>18.2f} {diff_str:>10} {indicator}")
    
    print("-" * 73)
    
    # Overall verdict
    overall_diff = eval_with["averages"]["ragas_score"] - eval_without["averages"]["ragas_score"]
    
    print(f"\n📈 Overall Impact of Reranking:")
    if overall_diff > 0.05:
        print(f"   ✅ Reranking IMPROVED quality by {overall_diff:.2f} ({overall_diff*100:.1f}%)")
    elif overall_diff < -0.05:
        print(f"   ⚠️ Reranking DECREASED quality by {abs(overall_diff):.2f} ({abs(overall_diff)*100:.1f}%)")
    else:
        print(f"   ➖ Reranking had minimal impact ({overall_diff:+.2f})")
    
    print(f"\n⏱️ Time:")
    print(f"   Without reranking: {eval_without['total_time_seconds']:.1f}s")
    print(f"   With reranking: {eval_with['total_time_seconds']:.1f}s")


def save_report(eval_without: dict, eval_with: dict, path: str):
    """Save evaluation report to JSON."""
    report = {
        "timestamp": datetime.now().isoformat(),
        "without_reranking": eval_without,
        "with_reranking": eval_with,
        "comparison": {
            "faithfulness_diff": eval_with["averages"]["faithfulness"] - eval_without["averages"]["faithfulness"],
            "answer_relevancy_diff": eval_with["averages"]["answer_relevancy"] - eval_without["averages"]["answer_relevancy"],
            "context_precision_diff": eval_with["averages"]["context_precision"] - eval_without["averages"]["context_precision"],
            "context_recall_diff": eval_with["averages"]["context_recall"] - eval_without["averages"]["context_recall"],
            "ragas_score_diff": eval_with["averages"]["ragas_score"] - eval_without["averages"]["ragas_score"],
        }
    }
    
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    
    print(f"\n📄 Report saved to: {path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Full RAGAS Evaluation")
    parser.add_argument("--save", type=str, help="Save report to file")
    parser.add_argument("--quick", action="store_true", help="Quick test with 3 samples")
    
    args = parser.parse_args()
    
    print("\n" + "=" * 70)
    print("🏥 HomeoRAG - Full RAGAS Evaluation")
    print("=" * 70)
    
    # Initialize pipeline
    print("\n📦 Initializing pipeline...")
    
    from src.config import OPENAI_API_KEY, LLM_CONFIG, EMBEDDING_CONFIG
    from src.vectorstore.vectorstore import ChromaVectorStore, ChromaConfig
    from src.embeddings.embeddings import OpenAIEmbeddingGenerator, EmbeddingConfig
    from src.reranking.reranking import CrossEncoderReranker, RerankerConfig
    from src.evaluation.evaluation import RAGASEvaluator
    from openai import OpenAI
    
    # ChromaDB
    chroma_config = ChromaConfig(mode="docker", host="localhost", port=8000)
    vector_store = ChromaVectorStore(chroma_config)
    vector_store.get_or_create_collection()
    
    # Embedder
    embedding_config = EmbeddingConfig(model=EMBEDDING_CONFIG["model"])
    embedder = OpenAIEmbeddingGenerator(embedding_config)
    
    # Reranker
    reranker_config = RerankerConfig(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", top_k=5)
    reranker = CrossEncoderReranker(reranker_config)
    
    # LLM
    llm_client = OpenAI(api_key=OPENAI_API_KEY)
    
    pipeline = {
        "vector_store": vector_store,
        "embedder": embedder,
        "reranker": reranker,
        "llm_client": llm_client
    }
    
    # Evaluator
    evaluator = RAGASEvaluator(model="gpt-4o-mini")
    
    # Select test questions
    test_questions = TEST_QUESTIONS[:3] if args.quick else TEST_QUESTIONS
    print(f"\n📝 Running evaluation on {len(test_questions)} questions...")
    
    # Run WITHOUT reranking
    eval_without = run_evaluation(pipeline, evaluator, test_questions, use_reranking=False)
    
    # Run WITH reranking
    eval_with = run_evaluation(pipeline, evaluator, test_questions, use_reranking=True)
    
    # Print comparison
    print_comparison(eval_without, eval_with)
    
    # Save report
    if args.save:
        save_report(eval_without, eval_with, args.save)
    
    print("\n✅ Evaluation complete!")


if __name__ == "__main__":
    main()