"""
Main Solver Module
Orchestrates retrieval, reranking, CoT generation, and verification.
"""

import os
from typing import List, Dict, Any, Optional
from openai import OpenAI

from .retrieval_reranking import RetrievalReranking
from .cot_generation import CoTGenerator
from .verification import StepVerifier
from .config import (
    DEFAULT_LLM_MODEL,
    DEFAULT_VERIFIER_MODEL,
    DEFAULT_INITIAL_RETRIEVE_K,
    DEFAULT_RERANK_K,
    DEFAULT_MAX_FEEDBACK_LOOPS,
    DEFAULT_TARGET_PASS_RATE,
    DEFAULT_MAX_STEPS_TO_VERIFY,
)


class ZeroShotRAGMathSolverOpenAI:
    """
    Zero-shot RAG-based math solver with verification and feedback loops.

    Pipeline:
    1. Retrieval → Reranking
    2. CoT Generation
    3. Step Verification
    4. Feedback Loop (if needed)
    5. Extra Retrieval (if needed)
    """

    def __init__(
        self,
        corpus: List[str],
        openai_api_key: str,
        llm_model: str = DEFAULT_LLM_MODEL,
        verifier_model: str = DEFAULT_VERIFIER_MODEL,
        initial_retrieve_k: int = DEFAULT_INITIAL_RETRIEVE_K,
        rerank_k: int = DEFAULT_RERANK_K,
        max_feedback_loops: int = DEFAULT_MAX_FEEDBACK_LOOPS,
        target_pass_rate: float = DEFAULT_TARGET_PASS_RATE,
        max_steps_to_verify: int = DEFAULT_MAX_STEPS_TO_VERIFY,
    ):
        """
        Initialize the RAG math solver.

        Args:
            corpus: List of documents/knowledge base
            openai_api_key: OpenAI API key
            llm_model: Model for solution generation
            verifier_model: Model for step verification
            initial_retrieve_k: Initial retrieval count
            rerank_k: Number of documents after reranking
            max_feedback_loops: Maximum feedback loop iterations
            target_pass_rate: Pass rate threshold to stop early
            max_steps_to_verify: Maximum steps to verify per attempt
        """
        # Validate and set up OpenAI client
        cleaned_key = openai_api_key.strip().splitlines()[0].strip()
        if not cleaned_key.startswith("sk-"):
            raise ValueError("openai_api_key does not look valid.")
        
        os.environ["OPENAI_API_KEY"] = cleaned_key
        self.client = OpenAI(api_key=cleaned_key)

        # Initialize components
        self.retriever = RetrievalReranking(
            corpus=corpus,
            initial_retrieve_k=initial_retrieve_k,
            rerank_k=rerank_k,
        )

        self.cot_generator = CoTGenerator(
            client=self.client,
            model=llm_model,
        )

        self.verifier = StepVerifier(
            client=self.client,
            model=verifier_model,
            max_steps_to_verify=max_steps_to_verify,
        )

        # Configuration
        self.corpus = corpus
        self.max_feedback_loops = max_feedback_loops
        self.target_pass_rate = target_pass_rate

    def solve(self, problem: str) -> Dict[str, Any]:
        """
        Solve a math problem using RAG + verification pipeline.

        Args:
            problem: Problem statement

        Returns:
            Dictionary with solution, verification results, and metadata
        """
        # Initial retrieval
        context_str, context_docs = self.retriever.retrieve_and_rerank(problem)

        feedback: str | None = None
        solution: Dict[str, Any] | None = None
        pass_rate = 0.0
        attempt_summaries = []

        # Feedback loop
        for attempt in range(1, self.max_feedback_loops + 1):
            # Generate solution
            solution = self.cot_generator.generate_solution(problem, context_str, feedback)
            steps = solution.get("reasoning_steps", [])

            # Verify steps
            verifications = self.verifier.verify_steps(problem, context_str, steps)
            
            if verifications:
                pass_rate = (
                    sum(1 for v in verifications if v.get("status") == "PASS") / len(verifications)
                )
            else:
                pass_rate = 0.0

            attempt_summaries.append({
                "attempt": attempt,
                "solution": solution,
                "verifications": verifications,
                "pass_rate": pass_rate,
                "num_steps": len(steps),
                "num_context_docs": len(context_docs),
            })

            # Check if we've reached target pass rate
            if pass_rate >= self.target_pass_rate:
                return {
                    "status": "SUCCESS",
                    "attempts": attempt,
                    "solution": solution,
                    "verifications": verifications,
                    "pass_rate": pass_rate,
                    "context_used": context_docs,
                    "total_prompt_tokens": (
                        self.cot_generator.total_prompt_tokens + 
                        self.verifier.total_prompt_tokens
                    ),
                    "total_completion_tokens": (
                        self.cot_generator.total_completion_tokens + 
                        self.verifier.total_completion_tokens
                    ),
                    "attempt_summaries": attempt_summaries,
                }

            # Build feedback from failed steps
            failed = [
                f"Step {i+1}: {v.get('explanation', '')}"
                for i, v in enumerate(verifications)
                if v.get("status") == "FAIL"
            ]
            feedback = "\n".join(failed)

            # Extra retrieval for next attempt
            if attempt < self.max_feedback_loops:
                extra_str, extra_docs = self.retriever.retrieve_and_rerank(
                    problem + "\nErrors: " + feedback,
                    k=8,
                )
                new_docs = [d for d in extra_docs if d not in context_docs]
                context_docs.extend(new_docs)
                context_str = "\n\n".join(context_docs)

        # Maximum loops reached
        return {
            "status": "FAILED",
            "attempts": self.max_feedback_loops,
            "solution": solution,
            "pass_rate": pass_rate,
            "attempt_summaries": attempt_summaries,
        }

    def get_token_usage(self) -> Dict[str, int]:
        """Get total token usage across all components."""
        cot_usage = self.cot_generator.get_token_usage()
        verifier_usage = self.verifier.get_token_usage()
        
        return {
            "total_prompt_tokens": cot_usage["total_prompt_tokens"] + verifier_usage["total_prompt_tokens"],
            "total_completion_tokens": cot_usage["total_completion_tokens"] + verifier_usage["total_completion_tokens"],
        }

    def reset_token_counters(self):
        """Reset token counters in all components."""
        self.cot_generator.reset_token_counters()
        self.verifier.reset_token_counters()

