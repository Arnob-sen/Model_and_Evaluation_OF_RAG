# Module Structure and Synchronization

This document explains how the modular RAG solver is organized and how modules interact with each other.

## Module Organization

```
rag_solver/
├── __init__.py              # Package exports
├── config.py                # Shared configuration constants
├── utils.py                 # Shared utility functions
├── retrieval_reranking.py  # Retrieval + Reranking module
├── cot_generation.py        # Chain of Thought generation module
├── verification.py         # Step verification module
├── solver.py               # Main orchestrator (uses all above)
├── evaluation.py          # Evaluation functions (uses solver)
└── visualization.py       # Plotting (uses evaluation results)
```

## Module Responsibilities

### 1. `config.py`
- **Purpose**: Centralized configuration constants
- **Exports**: Default values for models, retrieval settings, system prompts
- **Used by**: `solver.py`, `cot_generation.py`, `verification.py`
- **No dependencies**: Pure constants

### 2. `utils.py`
- **Purpose**: Shared utility functions
- **Exports**: `extract_gsm8k_gold_answer()`, `normalize_answer()`, `is_correct()`
- **Used by**: `evaluation.py`
- **No dependencies**: Pure functions

### 3. `retrieval_reranking.py`
- **Purpose**: Document retrieval and reranking
- **Class**: `RetrievalReranking`
- **Dependencies**: `sentence-transformers`, `faiss`, `numpy`
- **Used by**: `solver.py`
- **Key methods**:
  - `retrieve_and_rerank(query, k)` → Returns (context_string, list_of_docs)

### 4. `cot_generation.py`
- **Purpose**: Generate step-by-step solutions using Chain of Thought
- **Class**: `CoTGenerator`
- **Dependencies**: `openai` (OpenAI client)
- **Used by**: `solver.py`
- **Key methods**:
  - `generate_solution(problem, context, feedback)` → Returns solution dict
  - `get_token_usage()` → Returns token statistics
  - `reset_token_counters()` → Resets counters

### 5. `verification.py`
- **Purpose**: Verify reasoning steps for correctness
- **Class**: `StepVerifier`
- **Dependencies**: `openai` (OpenAI client)
- **Used by**: `solver.py`
- **Key methods**:
  - `verify_steps(problem, context, steps)` → Returns list of verifications
  - `get_token_usage()` → Returns token statistics
  - `reset_token_counters()` → Resets counters

### 6. `solver.py`
- **Purpose**: Main orchestrator that combines all components
- **Class**: `ZeroShotRAGMathSolverOpenAI`
- **Dependencies**: 
  - `retrieval_reranking.py` → `RetrievalReranking`
  - `cot_generation.py` → `CoTGenerator`
  - `verification.py` → `StepVerifier`
  - `config.py` → Configuration constants
- **Used by**: `evaluation.py`, end users
- **Key methods**:
  - `solve(problem)` → Main solving pipeline
  - `get_token_usage()` → Aggregates token usage from components
  - `reset_token_counters()` → Resets all component counters

### 7. `evaluation.py`
- **Purpose**: Evaluation functions for benchmarking
- **Dependencies**:
  - `solver.py` → `ZeroShotRAGMathSolverOpenAI`
  - `utils.py` → Utility functions
  - `openai` → For zero-shot baseline
- **Used by**: End users, `visualization.py`
- **Key functions**:
  - `zero_shot_solve()` → Baseline solver
  - `run_full_pipeline_with_logging()` → Detailed pipeline execution
  - `evaluate_zero_shot_on_gsm8k()` → Evaluate zero-shot baseline
  - `evaluate_full_pipeline_on_gsm8k()` → Evaluate full pipeline
  - `evaluate_zero_shot_on_indices()` → Matched evaluation (zero-shot)
  - `evaluate_full_pipeline_on_indices()` → Matched evaluation (full pipeline)

### 8. `visualization.py`
- **Purpose**: Plotting and visualization functions
- **Dependencies**: `matplotlib`, `numpy`
- **Used by**: End users
- **Key functions**:
  - `plot_accuracy_comparison()` → Compare accuracies
  - `plot_accuracy_per_attempt()` → Accuracy over attempts
  - `plot_pass_rate_per_attempt()` → Verifier pass rates
  - `plot_latency_comparison()` → Compare latencies
  - `plot_token_usage_comparison()` → Compare token usage
  - `plot_hallucination_rate()` → Hallucination analysis
  - `plot_all_comparisons()` → All plots at once

## Data Flow

### Solving a Problem

```
User
  ↓
solver.solve(problem)
  ↓
retriever.retrieve_and_rerank(problem)
  ↓ (context_str, context_docs)
cot_generator.generate_solution(problem, context_str, feedback)
  ↓ (solution with reasoning_steps)
verifier.verify_steps(problem, context_str, steps)
  ↓ (verifications)
[If pass_rate < target: feedback loop with extra retrieval]
  ↓
Return result with solution, verifications, metadata
```

### Evaluation Flow

```
User
  ↓
evaluation.evaluate_full_pipeline_on_gsm8k(solver, test_ds)
  ↓
For each problem:
  run_full_pipeline_with_logging(solver, problem)
    ↓
  solver.solve(problem) [see above flow]
  ↓
Collect results and compute metrics
  ↓
Return evaluation results dict
  ↓
visualization.plot_all_comparisons(zero_shot_results, full_results)
```

## Synchronization Points

1. **Token Tracking**: Both `CoTGenerator` and `StepVerifier` track tokens independently. `Solver` aggregates them via `get_token_usage()`.

2. **Context Management**: `Solver` manages context documents and passes context strings to both `CoTGenerator` and `StepVerifier`.

3. **Feedback Loop**: `Solver` builds feedback from `StepVerifier` results and passes it to `CoTGenerator` for the next attempt.

4. **Configuration**: All modules use shared constants from `config.py` for consistency.

5. **Error Handling**: Each module handles its own errors, and `Solver` coordinates error recovery in the feedback loop.

## Benefits of Modular Structure

1. **Separation of Concerns**: Each module has a single, clear responsibility
2. **Reusability**: Modules can be used independently or in different combinations
3. **Testability**: Each module can be tested in isolation
4. **Maintainability**: Changes to one module don't affect others (if interfaces are maintained)
5. **Extensibility**: Easy to add new retrieval methods, verification strategies, etc.

## Example: Using Modules Independently

```python
# Use retrieval independently
from rag_solver.retrieval_reranking import RetrievalReranking
retriever = RetrievalReranking(corpus=my_corpus)
context, docs = retriever.retrieve_and_rerank("my query")

# Use CoT generation independently
from rag_solver.cot_generation import CoTGenerator
from openai import OpenAI
client = OpenAI(api_key="...")
generator = CoTGenerator(client=client)
solution = generator.generate_solution(problem, context)

# Use verification independently
from rag_solver.verification import StepVerifier
verifier = StepVerifier(client=client)
verifications = verifier.verify_steps(problem, context, steps)
```

## Example: Using Full Pipeline

```python
# Use complete solver (orchestrates all modules)
from rag_solver import ZeroShotRAGMathSolverOpenAI
solver = ZeroShotRAGMathSolverOpenAI(corpus=my_corpus, openai_api_key="...")
result = solver.solve(problem)
```

