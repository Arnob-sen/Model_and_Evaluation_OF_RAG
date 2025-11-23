# RAG-based Math Solver

Modular implementation of a zero-shot RAG math solver with retrieval, reranking, Chain of Thought (CoT) generation, and step-by-step verification.

## Original Implementation

The original implementation with all solutions part by part can be found in `Model_Evaluaiton.ipynb`. This notebook contains:
- Complete step-by-step implementation of the RAG solver
- Evaluation code for GSM8K dataset
- Visualization and analysis code
- Example outputs and results

The modular Python package (`rag_solver/`) is a refactored version of the notebook, organized into separate modules for better maintainability and reusability.

## Structure

```
rag_solver/
├── __init__.py              # Package initialization
├── config.py                # Configuration constants
├── utils.py                 # Utility functions (answer normalization, etc.)
├── retrieval_reranking.py  # Retrieval and reranking module
├── cot_generation.py        # Chain of Thought solution generation
├── verification.py         # Step-by-step verification
├── solver.py               # Main solver orchestrator
├── evaluation.py          # Evaluation functions for GSM8K
└── visualization.py       # Plotting and visualization functions
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

```python
from rag_solver import ZeroShotRAGMathSolverOpenAI

# Define your knowledge corpus
corpus = [
    "Speed = distance / time. To convert minutes to hours, divide by 60.",
    "The area of a rectangle is length × width.",
    "Percentage change: (new - old)/old × 100%.",
]

# Initialize solver
solver = ZeroShotRAGMathSolverOpenAI(
    corpus=corpus,
    openai_api_key="your-api-key",
)

# Solve a problem
problem = "If a train travels 60 km in 45 minutes, what is its speed in km/h?"
result = solver.solve(problem)

print(result["solution"]["final_answer"])
```

### Evaluation on GSM8K

```python
from datasets import load_dataset
from openai import OpenAI
from rag_solver import ZeroShotRAGMathSolverOpenAI
from rag_solver.evaluation import (
    evaluate_zero_shot_on_gsm8k,
    evaluate_full_pipeline_on_gsm8k,
)
from rag_solver.visualization import plot_all_comparisons

# Load dataset
gsm8k = load_dataset("gsm8k", "main", token="your-hf-token")
test_ds = gsm8k["test"]

# Initialize OpenAI client
client = OpenAI(api_key="your-api-key")

# Evaluate zero-shot baseline
zero_shot_results = evaluate_zero_shot_on_gsm8k(
    test_ds=test_ds,
    client=client,
    max_problems=50,
)

# Evaluate full pipeline
solver = ZeroShotRAGMathSolverOpenAI(
    corpus=your_corpus,
    openai_api_key="your-api-key",
)
full_results = evaluate_full_pipeline_on_gsm8k(
    solver=solver,
    test_ds=test_ds,
    max_problems=20,
)

# Visualize results
plot_all_comparisons(zero_shot_results, full_results)
```

## Modules

### `retrieval_reranking.py`
Handles document retrieval using bi-encoder (SentenceTransformer) and reranking using cross-encoder.

### `cot_generation.py`
Generates step-by-step solutions using Chain of Thought reasoning with OpenAI API.

### `verification.py`
Verifies each reasoning step for mathematical correctness.

### `solver.py`
Main orchestrator that combines retrieval, reranking, CoT generation, and verification with feedback loops.

### `evaluation.py`
Evaluation functions for benchmarking on datasets like GSM8K.

### `visualization.py`
Plotting functions for visualizing evaluation results and metrics.

## Configuration

Default settings can be modified in `config.py` or passed as parameters when initializing the solver:

- `llm_model`: Model for solution generation (default: "gpt-4o-mini")
- `verifier_model`: Model for verification (default: "gpt-4o-mini")
- `initial_retrieve_k`: Initial retrieval count (default: 20)
- `rerank_k`: Documents after reranking (default: 5)
- `max_feedback_loops`: Maximum feedback iterations (default: 2)
- `target_pass_rate`: Pass rate threshold to stop early (default: 0.9)
- `max_steps_to_verify`: Maximum steps to verify per attempt (default: 6)

## Example Outputs and Results

### Example Solution Output

When solving a problem, the solver returns a detailed result with reasoning steps, verification status, and metadata:

```json
{
  "reasoning_steps": [
    "The train travels a distance of 60 km.",
    "The time taken is 45 minutes.",
    "To convert 45 minutes to hours, divide by 60: 45 / 60 = 0.75 hours.",
    "Now, use the formula for speed: Speed = distance / time.",
    "Substituting the values: Speed = 60 km / 0.75 hours.",
    "Calculating the speed: 60 / 0.75 = 80 km/h."
  ],
  "final_answer": "80 km/h"
}
```

**Output Summary:**
- Pass rate: 1.00
- Tokens used: 2039
- Status: SUCCESS
- Attempts: 1

The solver also provides a detailed thought process showing each step of the pipeline:
- Initial retrieval of documents
- Solution generation attempts
- Step-by-step verification
- Feedback loop iterations (if needed)

### Evaluation Results on GSM8K

When evaluating on the GSM8K dataset, the system generates comprehensive results comparing zero-shot baseline vs. full RAG + verification pipeline:

#### Zero-Shot Baseline Results
```
===== ZERO-SHOT (MATCHED) RESULTS =====
Problems evaluated       : 1319
Final accuracy           : 82.00%
Avg latency              : 4.14 sec/problem
Total tokens (prompt)    : 8184
Total tokens (completion): 8248
Avg tokens/problem       : 328.6
```

#### Full Pipeline Results
```
===== FULL PIPELINE (MATCHED) RESULTS =====
Problems evaluated       : 1319
Final accuracy           : 84.00%
Avg attempts per problem : 1.24
Avg context size         : 5.00 docs
Avg latency              : 15.49 sec/problem
Total tokens (prompt)    : 129770
Total tokens (completion): 20694
Avg tokens/problem       : 3009.3

Accuracy per attempt:
  Attempt 1: 82.00%
  Attempt 2: 83.33%

Verifier pass rate per attempt:
  Attempt 1: 92.70%
  Attempt 2: 77.08%
```

#### Hallucination Analysis
```
Answer-level hallucination rates:
  Zero-shot     : 18.00%
  Full pipeline : 16.00%

Approx overall step-level hallucination rate (full pipeline): 15.11%
```

### Generated Visualizations

The evaluation pipeline generates several graphs (available in `Model_Evaluaiton.ipynb`). Below are the actual visualization results from the evaluation:

#### 1. Final Accuracy Comparison
Bar chart comparing zero-shot vs. full pipeline accuracy on GSM8K dataset.

![Final Accuracy on GSM8K](assets/final_accuracy_on_GSM8K.jpeg)

#### 2. Accuracy per Attempt
Line plot showing how accuracy improves with each feedback loop attempt in the full pipeline.

![Accuracy per Attempt](assets/accuracy_per_attempt.jpeg)

#### 3. Verifier Pass Rate per Attempt
Line plot showing verification pass rates across attempts, indicating the quality of reasoning steps.

![Verifier Pass Rate per Attempt](assets/Verifier_pass_rate_per_attempt.jpeg)

#### 4. Latency Comparison
Bar chart comparing average latency between zero-shot and full pipeline methods.

![Latency Comparison](assets/latency_comparison.jpeg)

#### 5. Token Usage Comparison
Bar chart comparing token consumption per problem, showing the computational cost difference.

![Token Usage per Problem](assets/token_usage_per_problem.jpeg)

#### 6. Average Attempts Needed
Bar chart showing average number of attempts required by the full pipeline to reach a solution.

![Average Attempts Needed](assets/average_attempt_needed.jpeg)

#### 7. Hallucination Rate Analysis
Bar chart comparing answer-level hallucination rates between zero-shot and full pipeline methods.

![Average Hallucination Rate](assets/average_halucination_rate.jpeg)

All visualizations are automatically generated when using `plot_all_comparisons()` function from the `visualization` module.

