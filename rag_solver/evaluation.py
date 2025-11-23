"""
Evaluation Module
Functions for evaluating the solver on datasets like GSM8K.
"""

import json
import time
from typing import List, Dict, Any, Callable
import numpy as np
from openai import OpenAI

from .solver import ZeroShotRAGMathSolverOpenAI
from .utils import extract_gsm8k_gold_answer, is_correct


def zero_shot_solve(problem: str, client: OpenAI, model: str = "gpt-4o-mini") -> Dict[str, Any]:
    """
    Zero-shot baseline solver (no RAG, no verification).

    Args:
        problem: Problem statement
        client: OpenAI client
        model: Model to use

    Returns:
        Dictionary with solution and token usage
    """
    system_prompt = (
        "You are an expert mathematician. Solve the problem step by step. "
        "Return JSON with keys: reasoning_steps (list of strings), final_answer (string)."
    )

    user_prompt = f"""
Solve the following math word problem step by step.

Problem:
{problem}

Output ONLY valid JSON with exactly these keys:
{{"reasoning_steps": list of strings, "final_answer": string}}

Example:
{{"reasoning_steps": ["First...", "Then 2 + 2 = 4"], "final_answer": "4"}}
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.0,
    )

    usage = getattr(response, "usage", None)
    prompt_tokens = getattr(usage, "prompt_tokens", 0) if usage else 0
    completion_tokens = getattr(usage, "completion_tokens", 0) if usage else 0

    text = response.choices[0].message.content or ""
    try:
        solution = json.loads(text)
    except Exception:
        solution = {"reasoning_steps": [text.strip()], "final_answer": "unknown"}

    return {
        "solution": solution,
        "prompt_tokens_used": prompt_tokens,
        "completion_tokens_used": completion_tokens,
    }


def run_full_pipeline_with_logging(
    solver: ZeroShotRAGMathSolverOpenAI,
    problem: str,
) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Run full pipeline with detailed logging per attempt.

    Args:
        solver: Solver instance
        problem: Problem statement

    Returns:
        Tuple of (final_result, attempt_summaries)
    """
    prompt_tokens_before = solver.get_token_usage()["total_prompt_tokens"]
    completion_tokens_before = solver.get_token_usage()["total_completion_tokens"]

    # Reset counters for this run
    solver.reset_token_counters()

    context_str, context_docs = solver.retriever.retrieve_and_rerank(problem)
    feedback = None
    attempt_summaries = []
    solution = None
    pass_rate = 0.0
    status = "FAILED"
    last_attempt = 0

    for attempt in range(1, solver.max_feedback_loops + 1):
        solution = solver.cot_generator.generate_solution(problem, context_str, feedback)
        steps = solution.get("reasoning_steps", [])

        verifications = solver.verifier.verify_steps(problem, context_str, steps)
        if verifications:
            pass_rate = sum(1 for v in verifications if v.get("status") == "PASS") / len(verifications)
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
        last_attempt = attempt

        if pass_rate >= solver.target_pass_rate:
            status = "SUCCESS"
            break

        failed = [
            f"Step {i+1}: {v.get('explanation', '')}"
            for i, v in enumerate(verifications)
            if v.get("status") == "FAIL"
        ]
        feedback = "\n".join(failed)

        if attempt < solver.max_feedback_loops:
            extra_str, extra_docs = solver.retriever.retrieve_and_rerank(
                problem + "\nErrors: " + feedback,
                k=8,
            )
            new_docs = [d for d in extra_docs if d not in context_docs]
            context_docs.extend(new_docs)
            context_str = "\n\n".join(context_docs)

    usage = solver.get_token_usage()
    prompt_tokens_after = usage["total_prompt_tokens"]
    completion_tokens_after = usage["total_completion_tokens"]

    final_result = {
        "status": status,
        "attempts": last_attempt,
        "solution": solution,
        "pass_rate": pass_rate,
        "context_used": context_docs,
        "prompt_tokens_used": prompt_tokens_after,
        "completion_tokens_used": completion_tokens_after,
    }
    return final_result, attempt_summaries


def evaluate_zero_shot_on_gsm8k(
    test_ds,
    client: OpenAI,
    max_problems: int = 50,
    start_index: int = 0,
) -> Dict[str, Any]:
    """
    Evaluate zero-shot baseline on GSM8K dataset.

    Args:
        test_ds: GSM8K test dataset
        client: OpenAI client
        max_problems: Maximum number of problems to evaluate
        start_index: Starting index in dataset

    Returns:
        Dictionary with evaluation results
    """
    correct = 0
    total = 0
    latencies = []
    total_prompt_tokens = 0
    total_completion_tokens = 0

    idx = start_index
    n = len(test_ds)
    print("Running zero-shot baseline...")

    while total < max_problems and idx < n:
        ex = test_ds[idx]
        idx += 1

        q = ex["question"]
        gold_full = ex["answer"]
        gold_ans = extract_gsm8k_gold_answer(gold_full)

        try:
            t0 = time.time()
            res = zero_shot_solve(q, client)
            latency = time.time() - t0
        except Exception as e:
            print("Zero-shot error, skipping:", e)
            continue

        sol = res["solution"]
        pred = sol.get("final_answer", "")
        if is_correct(pred, gold_ans):
            correct += 1

        total += 1
        latencies.append(latency)
        total_prompt_tokens += res["prompt_tokens_used"]
        total_completion_tokens += res["completion_tokens_used"]

        if total % 10 == 0:
            print(f"Processed {total}/{max_problems} (zero-shot)...")

    if total == 0:
        print("No zero-shot problems evaluated.")
        return {
            "num_problems": 0,
            "final_accuracy": 0.0,
            "avg_latency_sec": 0.0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "avg_tokens_per_problem": 0.0,
        }

    final_accuracy = correct / total
    avg_latency = float(np.mean(latencies))
    avg_tokens_per_problem = (total_prompt_tokens + total_completion_tokens) / total

    results = {
        "num_problems": total,
        "final_accuracy": final_accuracy,
        "avg_latency_sec": avg_latency,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "avg_tokens_per_problem": avg_tokens_per_problem,
    }

    print("\n===== ZERO-SHOT RESULTS =====")
    print(f"Problems evaluated       : {results['num_problems']}")
    print(f"Final accuracy           : {results['final_accuracy']*100:.2f}%")
    print(f"Avg latency              : {results['avg_latency_sec']:.2f} sec/problem")
    print(f"Total tokens (prompt)    : {results['total_prompt_tokens']}")
    print(f"Total tokens (completion): {results['total_completion_tokens']}")
    print(f"Avg tokens/problem       : {results['avg_tokens_per_problem']:.1f}")
    return results


def evaluate_full_pipeline_on_gsm8k(
    solver: ZeroShotRAGMathSolverOpenAI,
    test_ds,
    max_problems: int = 20,
    start_index: int = 0,
) -> Dict[str, Any]:
    """
    Evaluate full RAG + verification pipeline on GSM8K dataset.

    Args:
        solver: Solver instance
        test_ds: GSM8K test dataset
        max_problems: Maximum number of problems to evaluate
        start_index: Starting index in dataset

    Returns:
        Dictionary with evaluation results
    """
    max_attempts = solver.max_feedback_loops

    correct_final = 0
    total = 0

    correct_at_attempt = [0] * max_attempts
    total_at_attempt = [0] * max_attempts
    pass_rates_per_attempt = [[] for _ in range(max_attempts)]

    attempts_list = []
    context_sizes = []
    latencies = []
    total_prompt_tokens = 0
    total_completion_tokens = 0

    idx = start_index
    n = len(test_ds)

    print("Running full RAG + verification pipeline...")

    while total < max_problems and idx < n:
        ex = test_ds[idx]
        idx += 1

        question = ex["question"]
        gold_full = ex["answer"]
        gold_ans = extract_gsm8k_gold_answer(gold_full)

        try:
            t0 = time.time()
            final_result, attempt_summaries = run_full_pipeline_with_logging(solver, question)
            latency = time.time() - t0
        except Exception as e:
            print("Full pipeline error, skipping:", e)
            continue

        total += 1
        attempts_used = final_result["attempts"]
        attempts_list.append(attempts_used)
        context_sizes.append(len(final_result["context_used"]))
        latencies.append(latency)

        total_prompt_tokens += final_result["prompt_tokens_used"]
        total_completion_tokens += final_result["completion_tokens_used"]

        final_pred = final_result["solution"].get("final_answer", "") if final_result["solution"] else ""
        if is_correct(final_pred, gold_ans):
            correct_final += 1

        for attempt_info in attempt_summaries:
            a = attempt_info["attempt"]
            if a > max_attempts:
                continue
            pred_a = attempt_info["solution"].get("final_answer", "")
            total_at_attempt[a - 1] += 1
            if is_correct(pred_a, gold_ans):
                correct_at_attempt[a - 1] += 1
            pass_rates_per_attempt[a - 1].append(attempt_info["pass_rate"])

        print(f"Full pipeline: processed {total}/{max_problems} problems so far...")

    if total == 0:
        print("No full-pipeline problems evaluated.")
        return {
            "num_problems": 0,
            "final_accuracy": 0.0,
            "accuracy_per_attempt": [],
            "avg_pass_rate_per_attempt": [],
            "avg_attempts": 0.0,
            "avg_context_size": 0.0,
            "avg_latency_sec": 0.0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "avg_tokens_per_problem": 0.0,
        }

    final_accuracy = correct_final / total
    accuracy_per_attempt = [
        (correct_at_attempt[i] / total_at_attempt[i]) if total_at_attempt[i] > 0 else 0.0
        for i in range(max_attempts)
    ]
    avg_pass_rate_per_attempt = [
        float(np.mean(pass_rates_per_attempt[i])) if pass_rates_per_attempt[i] else 0.0
        for i in range(max_attempts)
    ]
    avg_attempts = float(np.mean(attempts_list))
    avg_context_size = float(np.mean(context_sizes))
    avg_latency = float(np.mean(latencies))
    total_tokens = total_prompt_tokens + total_completion_tokens
    avg_tokens_per_problem = total_tokens / total

    results = {
        "num_problems": total,
        "final_accuracy": final_accuracy,
        "accuracy_per_attempt": accuracy_per_attempt,
        "avg_pass_rate_per_attempt": avg_pass_rate_per_attempt,
        "avg_attempts": avg_attempts,
        "avg_context_size": avg_context_size,
        "avg_latency_sec": avg_latency,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "avg_tokens_per_problem": avg_tokens_per_problem,
    }

    print("\n===== FULL PIPELINE RESULTS =====")
    print(f"Problems evaluated       : {results['num_problems']}")
    print(f"Final accuracy           : {results['final_accuracy']*100:.2f}%")
    print(f"Avg attempts per problem : {results['avg_attempts']:.2f}")
    print(f"Avg context size         : {results['avg_context_size']:.2f} docs")
    print(f"Avg latency              : {results['avg_latency_sec']:.2f} sec/problem")
    print(f"Total tokens (prompt)    : {results['total_prompt_tokens']}")
    print(f"Total tokens (completion): {results['total_completion_tokens']}")
    print(f"Avg tokens/problem       : {results['avg_tokens_per_problem']:.1f}")
    print("\nAccuracy per attempt:")
    for i, acc in enumerate(results["accuracy_per_attempt"], start=1):
        print(f"  Attempt {i}: {acc*100:.2f}%")
    print("\nVerifier pass rate per attempt:")
    for i, pr in enumerate(results["avg_pass_rate_per_attempt"], start=1):
        print(f"  Attempt {i}: {pr*100:.2f}%")

    return results


def evaluate_zero_shot_on_indices(
    test_ds,
    client: OpenAI,
    indices: List[int],
) -> Dict[str, Any]:
    """
    Evaluate zero-shot on specific indices (for matched evaluation).

    Args:
        test_ds: GSM8K test dataset
        client: OpenAI client
        indices: List of indices to evaluate

    Returns:
        Dictionary with evaluation results
    """
    correct = 0
    total = 0
    latencies = []
    total_prompt_tokens = 0
    total_completion_tokens = 0

    print(f"Running zero-shot baseline on {len(indices)} fixed problems...")

    for k, idx in enumerate(indices, start=1):
        ex = test_ds[idx]
        q = ex["question"]
        gold_full = ex["answer"]
        gold_ans = extract_gsm8k_gold_answer(gold_full)

        try:
            t0 = time.time()
            res = zero_shot_solve(q, client)
            latency = time.time() - t0
            sol = res["solution"]
            pred = sol.get("final_answer", "")
            tokens_prompt = res["prompt_tokens_used"]
            tokens_completion = res["completion_tokens_used"]
        except Exception as e:
            print(f"[Zero-shot] Error on index {idx}, counting as incorrect:", e)
            latency = 0.0
            pred = ""
            tokens_prompt = 0
            tokens_completion = 0

        if is_correct(pred, gold_ans):
            correct += 1

        total += 1
        latencies.append(latency)
        total_prompt_tokens += tokens_prompt
        total_completion_tokens += tokens_completion

        if k % 10 == 0:
            print(f"  Processed {k}/{len(indices)} problems (zero-shot)...")

    if total == 0:
        return {
            "num_problems": 0,
            "final_accuracy": 0.0,
            "avg_latency_sec": 0.0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "avg_tokens_per_problem": 0.0,
        }

    final_accuracy = correct / total
    avg_latency = float(np.mean(latencies))
    avg_tokens_per_problem = (total_prompt_tokens + total_completion_tokens) / total

    results = {
        "num_problems": total,
        "final_accuracy": final_accuracy,
        "avg_latency_sec": avg_latency,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "avg_tokens_per_problem": avg_tokens_per_problem,
    }

    print("\n===== ZERO-SHOT (MATCHED) RESULTS =====")
    print(f"Problems evaluated       : {results['num_problems']}")
    print(f"Final accuracy           : {results['final_accuracy']*100:.2f}%")
    print(f"Avg latency              : {results['avg_latency_sec']:.2f} sec/problem")
    print(f"Total tokens (prompt)    : {results['total_prompt_tokens']}")
    print(f"Total tokens (completion): {results['total_completion_tokens']}")
    print(f"Avg tokens/problem       : {results['avg_tokens_per_problem']:.1f}")

    return results


def evaluate_full_pipeline_on_indices(
    solver: ZeroShotRAGMathSolverOpenAI,
    test_ds,
    indices: List[int],
) -> Dict[str, Any]:
    """
    Evaluate full pipeline on specific indices (for matched evaluation).

    Args:
        solver: Solver instance
        test_ds: GSM8K test dataset
        indices: List of indices to evaluate

    Returns:
        Dictionary with evaluation results
    """
    max_attempts = solver.max_feedback_loops

    correct_final = 0
    total = 0

    correct_at_attempt = [0] * max_attempts
    total_at_attempt = [0] * max_attempts
    pass_rates_per_attempt = [[] for _ in range(max_attempts)]

    attempts_list = []
    context_sizes = []
    latencies = []
    total_prompt_tokens = 0
    total_completion_tokens = 0

    print(f"Running FULL pipeline on {len(indices)} fixed problems...")

    for k, idx in enumerate(indices, start=1):
        ex = test_ds[idx]
        question = ex["question"]
        gold_full = ex["answer"]
        gold_ans = extract_gsm8k_gold_answer(gold_full)

        try:
            t0 = time.time()
            final_result, attempt_summaries = run_full_pipeline_with_logging(solver, question)
            latency = time.time() - t0
        except Exception as e:
            print(f"[Full pipeline] Error on index {idx}, counting as incorrect:", e)
            final_result = {
                "attempts": 0,
                "solution": {"final_answer": ""},
                "context_used": [],
                "prompt_tokens_used": 0,
                "completion_tokens_used": 0,
            }
            attempt_summaries = []
            latency = 0.0

        total += 1
        attempts_used = final_result["attempts"]
        attempts_list.append(attempts_used)
        context_sizes.append(len(final_result["context_used"]))
        latencies.append(latency)

        total_prompt_tokens += final_result["prompt_tokens_used"]
        total_completion_tokens += final_result["completion_tokens_used"]

        final_pred = final_result["solution"].get("final_answer", "") if final_result["solution"] else ""
        if is_correct(final_pred, gold_ans):
            correct_final += 1

        for attempt_info in attempt_summaries:
            a = attempt_info["attempt"]
            if a > max_attempts:
                continue
            pred_a = attempt_info["solution"].get("final_answer", "")
            total_at_attempt[a - 1] += 1
            if is_correct(pred_a, gold_ans):
                correct_at_attempt[a - 1] += 1
            pass_rates_per_attempt[a - 1].append(attempt_info["pass_rate"])

        if k % 5 == 0:
            print(f"  Processed {k}/{len(indices)} problems (full pipeline)...")

    if total == 0:
        return {
            "num_problems": 0,
            "final_accuracy": 0.0,
            "accuracy_per_attempt": [],
            "avg_pass_rate_per_attempt": [],
            "avg_attempts": 0.0,
            "avg_context_size": 0.0,
            "avg_latency_sec": 0.0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "avg_tokens_per_problem": 0.0,
        }

    final_accuracy = correct_final / total
    accuracy_per_attempt = [
        (correct_at_attempt[i] / total_at_attempt[i]) if total_at_attempt[i] > 0 else 0.0
        for i in range(max_attempts)
    ]
    avg_pass_rate_per_attempt = [
        float(np.mean(pass_rates_per_attempt[i])) if pass_rates_per_attempt[i] else 0.0
        for i in range(max_attempts)
    ]
    avg_attempts = float(np.mean(attempts_list)) if attempts_list else 0.0
    avg_context_size = float(np.mean(context_sizes)) if context_sizes else 0.0
    avg_latency = float(np.mean(latencies)) if latencies else 0.0
    total_tokens = total_prompt_tokens + total_completion_tokens
    avg_tokens_per_problem = total_tokens / total

    results = {
        "num_problems": total,
        "final_accuracy": final_accuracy,
        "accuracy_per_attempt": accuracy_per_attempt,
        "avg_pass_rate_per_attempt": avg_pass_rate_per_attempt,
        "avg_attempts": avg_attempts,
        "avg_context_size": avg_context_size,
        "avg_latency_sec": avg_latency,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "avg_tokens_per_problem": avg_tokens_per_problem,
    }

    print("\n===== FULL PIPELINE (MATCHED) RESULTS =====")
    print(f"Problems evaluated       : {results['num_problems']}")
    print(f"Final accuracy           : {results['final_accuracy']*100:.2f}%")
    print(f"Avg attempts per problem : {results['avg_attempts']:.2f}")
    print(f"Avg context size         : {results['avg_context_size']:.2f} docs")
    print(f"Avg latency              : {results['avg_latency_sec']:.2f} sec/problem")
    print(f"Total tokens (prompt)    : {results['total_prompt_tokens']}")
    print(f"Total tokens (completion): {results['total_completion_tokens']}")
    print(f"Avg tokens/problem       : {results['avg_tokens_per_problem']:.1f}")
    print("\nAccuracy per attempt:")
    for i, acc in enumerate(results["accuracy_per_attempt"], start=1):
        print(f"  Attempt {i}: {acc*100:.2f}%")
    print("\nVerifier pass rate per attempt:")
    for i, pr in enumerate(results["avg_pass_rate_per_attempt"], start=1):
        print(f"  Attempt {i}: {pr*100:.2f}%")

    return results

