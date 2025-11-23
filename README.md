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

