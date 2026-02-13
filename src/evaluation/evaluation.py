"""
RAGAS Evaluation Module for HomeoRAG

Evaluates RAG pipeline quality using RAGAS metrics:
- Faithfulness: Is the answer grounded in the context?
- Answer Relevancy: Is the answer relevant to the question?
- Context Precision: Are retrieved contexts relevant?
- Context Recall: Did we retrieve all relevant contexts?

Author: HomeoRAG Team
"""

import os
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field, asdict
from datetime import datetime
import logging

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class EvaluationSample:
    """Single evaluation sample."""
    question: str
    answer: str  # Generated answer
    contexts: List[str]  # Retrieved contexts
    ground_truth: str = ""  # Expected answer (for recall)
    
    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class EvaluationResult:
    """Evaluation results for a sample."""
    sample_id: int
    question: str
    
    # RAGAS metrics (0-1 scale)
    faithfulness: float = 0.0
    answer_relevancy: float = 0.0
    context_precision: float = 0.0
    context_recall: float = 0.0
    
    # Aggregate
    ragas_score: float = 0.0
    
    # Metadata
    evaluation_time_ms: float = 0.0
    error: str = None


@dataclass  
class EvaluationReport:
    """Complete evaluation report."""
    timestamp: str
    num_samples: int
    
    # Aggregate scores
    avg_faithfulness: float = 0.0
    avg_answer_relevancy: float = 0.0
    avg_context_precision: float = 0.0
    avg_context_recall: float = 0.0
    avg_ragas_score: float = 0.0
    
    # Individual results
    results: List[EvaluationResult] = field(default_factory=list)
    
    # Config used
    config: Dict = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            "timestamp": self.timestamp,
            "num_samples": self.num_samples,
            "aggregate_scores": {
                "faithfulness": self.avg_faithfulness,
                "answer_relevancy": self.avg_answer_relevancy,
                "context_precision": self.avg_context_precision,
                "context_recall": self.avg_context_recall,
                "ragas_score": self.avg_ragas_score
            },
            "results": [asdict(r) for r in self.results],
            "config": self.config
        }


# =============================================================================
# RAGAS EVALUATOR
# =============================================================================

class RAGASEvaluator:
    """
    Evaluates RAG pipeline using RAGAS metrics.
    Uses LLM-as-judge approach for evaluation.
    """
    
    def __init__(
        self,
        api_key: str = None,
        model: str = "gpt-4o-mini"
    ):
        """
        Initialize RAGAS evaluator.
        
        Args:
            api_key: OpenAI API key
            model: Model for evaluation
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY required")
        
        from openai import OpenAI
        self.client = OpenAI(api_key=self.api_key)
        
        logger.info(f"✅ RAGAS Evaluator initialized with model: {model}")
    
    def evaluate_faithfulness(
        self,
        answer: str,
        contexts: List[str]
    ) -> float:
        """
        Evaluate if answer is grounded in contexts.
        Faithfulness = (claims supported by context) / (total claims)
        """
        if not answer or not contexts:
            return 0.0
        
        context_text = "\n\n".join(contexts)
        
        prompt = f"""Evaluate if the following answer is faithful to (supported by) the given contexts.

CONTEXTS:
{context_text}

ANSWER:
{answer}

Score the faithfulness from 0.0 to 1.0:
- 1.0: Every claim in the answer is directly supported by the contexts
- 0.5: Some claims are supported, some are not
- 0.0: The answer contains claims not found in the contexts

Respond with ONLY a number between 0.0 and 1.0."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=10
            )
            score = float(response.choices[0].message.content.strip())
            return min(max(score, 0.0), 1.0)
        except Exception as e:
            logger.warning(f"Faithfulness evaluation failed: {e}")
            return 0.0
    
    def evaluate_answer_relevancy(
        self,
        question: str,
        answer: str
    ) -> float:
        """Evaluate if answer is relevant to the question."""
        if not question or not answer:
            return 0.0
        
        prompt = f"""Evaluate if the following answer is relevant to the question.

QUESTION: {question}

ANSWER: {answer}

Score the relevancy from 0.0 to 1.0:
- 1.0: The answer directly and completely addresses the question
- 0.5: The answer partially addresses the question
- 0.0: The answer is not relevant to the question

Respond with ONLY a number between 0.0 and 1.0."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=10
            )
            score = float(response.choices[0].message.content.strip())
            return min(max(score, 0.0), 1.0)
        except Exception as e:
            logger.warning(f"Answer relevancy evaluation failed: {e}")
            return 0.0
    
    def evaluate_context_precision(
        self,
        question: str,
        contexts: List[str]
    ) -> float:
        """
        Evaluate if retrieved contexts are relevant to the question.
        Precision = (relevant contexts) / (total contexts)
        """
        if not question or not contexts:
            return 0.0
        
        relevant_count = 0
        
        for context in contexts:
            prompt = f"""Is this context relevant to answering the question?

QUESTION: {question}

CONTEXT: {context}

Respond with ONLY 'yes' or 'no'."""

            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=5
                )
                if "yes" in response.choices[0].message.content.lower():
                    relevant_count += 1
            except Exception:
                pass
        
        return relevant_count / len(contexts)
    
    def evaluate_context_recall(
        self,
        question: str,
        contexts: List[str],
        ground_truth: str
    ) -> float:
        """
        Evaluate if contexts contain info needed to answer.
        Requires ground truth answer for comparison.
        """
        if not ground_truth:
            return 0.0
        
        context_text = "\n\n".join(contexts)
        
        prompt = f"""Given the ground truth answer, evaluate if the contexts contain enough information to generate this answer.

QUESTION: {question}

GROUND TRUTH ANSWER: {ground_truth}

CONTEXTS:
{context_text}

Score the recall from 0.0 to 1.0:
- 1.0: Contexts contain all information needed for the ground truth answer
- 0.5: Contexts contain partial information
- 0.0: Contexts don't contain the needed information

Respond with ONLY a number between 0.0 and 1.0."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=10
            )
            score = float(response.choices[0].message.content.strip())
            return min(max(score, 0.0), 1.0)
        except Exception as e:
            logger.warning(f"Context recall evaluation failed: {e}")
            return 0.0
    
    def evaluate_sample(
        self,
        sample: EvaluationSample,
        sample_id: int = 0
    ) -> EvaluationResult:
        """Evaluate a single sample."""
        import time
        start = time.time()
        
        try:
            faithfulness = self.evaluate_faithfulness(sample.answer, sample.contexts)
            answer_relevancy = self.evaluate_answer_relevancy(sample.question, sample.answer)
            context_precision = self.evaluate_context_precision(sample.question, sample.contexts)
            context_recall = self.evaluate_context_recall(
                sample.question, sample.contexts, sample.ground_truth
            ) if sample.ground_truth else 0.0
            
            # Calculate RAGAS score (harmonic mean)
            scores = [faithfulness, answer_relevancy, context_precision]
            if sample.ground_truth:
                scores.append(context_recall)
            
            if all(s > 0 for s in scores):
                ragas_score = len(scores) / sum(1/s for s in scores)
            else:
                ragas_score = 0.0
            
            elapsed = (time.time() - start) * 1000
            
            return EvaluationResult(
                sample_id=sample_id,
                question=sample.question,
                faithfulness=faithfulness,
                answer_relevancy=answer_relevancy,
                context_precision=context_precision,
                context_recall=context_recall,
                ragas_score=ragas_score,
                evaluation_time_ms=elapsed
            )
            
        except Exception as e:
            return EvaluationResult(
                sample_id=sample_id,
                question=sample.question,
                error=str(e)
            )
    
    def evaluate_dataset(
        self,
        samples: List[EvaluationSample],
        verbose: bool = True
    ) -> EvaluationReport:
        """Evaluate a dataset of samples."""
        if verbose:
            print("=" * 60)
            print("🧪 RAGAS Evaluation")
            print("=" * 60)
            print(f"Samples: {len(samples)}")
            print(f"Model: {self.model}")
        
        results = []
        
        for i, sample in enumerate(samples):
            if verbose:
                print(f"\n📝 Sample {i+1}/{len(samples)}: {sample.question[:50]}...")
            
            result = self.evaluate_sample(sample, sample_id=i)
            results.append(result)
            
            if verbose and not result.error:
                print(f"   Faithfulness: {result.faithfulness:.2f}")
                print(f"   Answer Relevancy: {result.answer_relevancy:.2f}")
                print(f"   Context Precision: {result.context_precision:.2f}")
                if sample.ground_truth:
                    print(f"   Context Recall: {result.context_recall:.2f}")
                print(f"   RAGAS Score: {result.ragas_score:.2f}")
        
        # Calculate averages
        valid_results = [r for r in results if not r.error]
        
        if valid_results:
            avg_faithfulness = sum(r.faithfulness for r in valid_results) / len(valid_results)
            avg_answer_relevancy = sum(r.answer_relevancy for r in valid_results) / len(valid_results)
            avg_context_precision = sum(r.context_precision for r in valid_results) / len(valid_results)
            avg_context_recall = sum(r.context_recall for r in valid_results) / len(valid_results)
            avg_ragas_score = sum(r.ragas_score for r in valid_results) / len(valid_results)
        else:
            avg_faithfulness = avg_answer_relevancy = avg_context_precision = 0.0
            avg_context_recall = avg_ragas_score = 0.0
        
        report = EvaluationReport(
            timestamp=datetime.now().isoformat(),
            num_samples=len(samples),
            avg_faithfulness=avg_faithfulness,
            avg_answer_relevancy=avg_answer_relevancy,
            avg_context_precision=avg_context_precision,
            avg_context_recall=avg_context_recall,
            avg_ragas_score=avg_ragas_score,
            results=results,
            config={"model": self.model}
        )
        
        if verbose:
            print("\n" + "=" * 60)
            print("📊 EVALUATION SUMMARY")
            print("=" * 60)
            print(f"   Faithfulness:       {avg_faithfulness:.2f}")
            print(f"   Answer Relevancy:   {avg_answer_relevancy:.2f}")
            print(f"   Context Precision:  {avg_context_precision:.2f}")
            print(f"   Context Recall:     {avg_context_recall:.2f}")
            print(f"   ─────────────────────────")
            print(f"   RAGAS Score:        {avg_ragas_score:.2f}")
        
        return report
    
    def save_report(self, report: EvaluationReport, path: str):
        """Save evaluation report to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, "w") as f:
            json.dump(report.to_dict(), f, indent=2)
        
        logger.info(f"📄 Report saved to: {path}")


# =============================================================================
# TEST DATASET
# =============================================================================

HOMEORAG_TEST_QUESTIONS = [
    {
        "question": "What are the mental symptoms of Arsenicum Album?",
        "ground_truth": "Arsenicum Album has great anguish and restlessness, fear of death, fear of being left alone, despair, and changes place continually."
    },
    {
        "question": "What remedies help with anxiety and fear?",
        "ground_truth": "Aconitum Napellus for sudden fear and panic, Arsenicum Album for restless anxiety, Argentum Nitricum for anticipatory anxiety."
    },
    {
        "question": "What are the stomach symptoms of Nux Vomica?",
        "ground_truth": "Nux Vomica has sour taste, nausea in morning, weight and pain in stomach after eating, worse from coffee, tobacco, and alcohol."
    },
]


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("🧪 Testing RAGAS Evaluator")
    print("=" * 60)
    
    evaluator = RAGASEvaluator()
    
    sample = EvaluationSample(
        question="What are the symptoms of Arsenicum Album?",
        answer="Arsenicum Album has great anguish and restlessness, fear of death.",
        contexts=["ARSENICUM ALBUM: Great anguish and restlessness. Fear of death."],
        ground_truth="Arsenicum has anguish, restlessness, and fear of death."
    )
    
    result = evaluator.evaluate_sample(sample)
    
    print(f"\nResults:")
    print(f"  Faithfulness: {result.faithfulness:.2f}")
    print(f"  Answer Relevancy: {result.answer_relevancy:.2f}")
    print(f"  Context Precision: {result.context_precision:.2f}")
    print(f"  Context Recall: {result.context_recall:.2f}")
    print(f"  RAGAS Score: {result.ragas_score:.2f}")
    
    print("\n✅ Test complete!")