"""
Example usage of the RAG-based Math Solver modules
"""

from openai import OpenAI
from datasets import load_dataset
from rag_solver import ZeroShotRAGMathSolverOpenAI
from rag_solver.evaluation import (
    evaluate_zero_shot_on_gsm8k,
    evaluate_full_pipeline_on_gsm8k,
    evaluate_zero_shot_on_indices,
    evaluate_full_pipeline_on_indices,
)
from rag_solver.visualization import plot_all_comparisons

# =========================================================
# Example 1: Basic usage - solve a single problem
# =========================================================

def example_basic_usage():
    """Example of solving a single problem."""
    # Define your knowledge corpus
    corpus = [
        "Speed = distance / time. To convert minutes to hours, divide by 60.",
        "The area of a rectangle is length × width.",
        "Percentage change: (new - old)/old × 100%.",
        "Compound interest: A = P(1 + r)^t",
    ]

    # Initialize solver
    solver = ZeroShotRAGMathSolverOpenAI(
        corpus=corpus,
        openai_api_key="your-api-key-here",
    )

    # Solve a problem
    problem = "If a train travels 60 km in 45 minutes, what is its speed in km/h?"
    result = solver.solve(problem)

    print("Solution:", result["solution"]["final_answer"])
    print("Status:", result["status"])
    print("Pass rate:", result["pass_rate"])


# =========================================================
# Example 2: Evaluation on GSM8K dataset
# =========================================================

def example_evaluation():
    """Example of evaluating on GSM8K dataset."""
    # Load dataset (requires HuggingFace token)
    hf_token = "your-hf-token"
    gsm8k = load_dataset("gsm8k", "main", token=hf_token)
    test_ds = gsm8k["test"]

    # Initialize OpenAI client
    client = OpenAI(api_key="your-api-key")

    # Define corpus
    math_corpus = [
        "Speed = distance / time. To convert minutes to hours, divide by 60.",
        "The area of a rectangle is length × width.",
        "Percentage change: (new - old)/old × 100%.",
        "Compound interest: A = P(1 + r)^t",
    ]

    # Evaluate zero-shot baseline
    zero_shot_results = evaluate_zero_shot_on_gsm8k(
        test_ds=test_ds,
        client=client,
        max_problems=50,
        start_index=0,
    )

    # Evaluate full pipeline
    solver = ZeroShotRAGMathSolverOpenAI(
        corpus=math_corpus,
        openai_api_key="your-api-key",
        max_feedback_loops=2,
        target_pass_rate=0.9,
        max_steps_to_verify=6,
    )

    full_results = evaluate_full_pipeline_on_gsm8k(
        solver=solver,
        test_ds=test_ds,
        max_problems=20,
        start_index=0,
    )

    # Visualize results
    plot_all_comparisons(zero_shot_results, full_results)


# =========================================================
# Example 3: Matched evaluation (same problems for both methods)
# =========================================================

def example_matched_evaluation():
    """Example of matched evaluation on same problem set."""
    # Load dataset
    hf_token = "your-hf-token"
    gsm8k = load_dataset("gsm8k", "main", token=hf_token)
    test_ds = gsm8k["test"]

    # Initialize OpenAI client
    client = OpenAI(api_key="your-api-key")

    # Define corpus
    math_corpus = [
        "Speed = distance / time. To convert minutes to hours, divide by 60.",
        "The area of a rectangle is length × width.",
        "Percentage change: (new - old)/old × 100%.",
        "Compound interest: A = P(1 + r)^t",
    ]

    # Select same indices for both methods
    num_problems = 50
    start_index = 0
    max_index = min(start_index + num_problems, len(test_ds))
    matched_indices = list(range(start_index, max_index))

    print(f"Using indices {matched_indices[0]}–{matched_indices[-1]} (total {len(matched_indices)}) for BOTH methods.\n")

    # Evaluate zero-shot on matched indices
    zero_shot_results = evaluate_zero_shot_on_indices(
        test_ds=test_ds,
        client=client,
        indices=matched_indices,
    )

    # Evaluate full pipeline on matched indices
    solver = ZeroShotRAGMathSolverOpenAI(
        corpus=math_corpus,
        openai_api_key="your-api-key",
    )

    full_results = evaluate_full_pipeline_on_indices(
        solver=solver,
        test_ds=test_ds,
        indices=matched_indices,
    )

    # Visualize results
    plot_all_comparisons(zero_shot_results, full_results, title_suffix=" (matched subset)")


if __name__ == "__main__":
    # Uncomment the example you want to run:
    # example_basic_usage()
    # example_evaluation()
    # example_matched_evaluation()
    pass

