"""
Visualization Module
Functions for plotting evaluation results and metrics.
"""

import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, Any


def plot_accuracy_comparison(
    zero_shot_results: Dict[str, Any],
    full_results: Dict[str, Any],
    title_suffix: str = "",
):
    """Plot accuracy comparison between zero-shot and full pipeline."""
    methods = ["Zero-shot", "Full pipeline"]
    acc_values = [
        zero_shot_results.get("final_accuracy", 0.0) * 100,
        full_results.get("final_accuracy", 0.0) * 100,
    ]

    plt.figure()
    x = np.arange(len(methods))
    plt.bar(x, acc_values)
    plt.xticks(x, methods)
    plt.ylabel("Accuracy (%)")
    plt.title(f"Final Accuracy on GSM8K{title_suffix}")
    for i, v in enumerate(acc_values):
        plt.text(i, v + 1, f"{v:.1f}%", ha="center")
    plt.ylim(0, max(acc_values) * 1.2 if acc_values else 1)
    plt.show()


def plot_accuracy_per_attempt(full_results: Dict[str, Any]):
    """Plot accuracy per attempt for full pipeline."""
    acc_per_attempt = full_results.get("accuracy_per_attempt", [])
    if not acc_per_attempt:
        print("No accuracy_per_attempt data found in full_results.")
        return

    attempts = np.arange(1, len(acc_per_attempt) + 1)
    acc_per_attempt_pct = [a * 100 for a in acc_per_attempt]

    plt.figure()
    plt.plot(attempts, acc_per_attempt_pct, marker="o")
    plt.xticks(attempts)
    plt.xlabel("Attempt")
    plt.ylabel("Accuracy at this attempt (%)")
    plt.title("Accuracy per Attempt (Full RAG + Verification)")
    for a, v in zip(attempts, acc_per_attempt_pct):
        plt.text(a, v + 1, f"{v:.1f}%", ha="center")
    plt.ylim(0, max(acc_per_attempt_pct) * 1.2 if acc_per_attempt_pct else 1)
    plt.show()


def plot_pass_rate_per_attempt(full_results: Dict[str, Any]):
    """Plot verifier pass rate per attempt."""
    pass_rate_per_attempt = full_results.get("avg_pass_rate_per_attempt", [])
    if not pass_rate_per_attempt:
        print("No avg_pass_rate_per_attempt data found in full_results.")
        return

    attempts = np.arange(1, len(pass_rate_per_attempt) + 1)
    pass_rate_pct = [p * 100 for p in pass_rate_per_attempt]

    plt.figure()
    plt.plot(attempts, pass_rate_pct, marker="o")
    plt.xticks(attempts)
    plt.xlabel("Attempt")
    plt.ylabel("Average verifier pass rate (%)")
    plt.title("Verifier Pass Rate per Attempt")
    for a, v in zip(attempts, pass_rate_pct):
        plt.text(a, v + 1, f"{v:.1f}%", ha="center")
    plt.ylim(0, max(pass_rate_pct) * 1.2 if pass_rate_pct else 1)
    plt.show()


def plot_latency_comparison(
    zero_shot_results: Dict[str, Any],
    full_results: Dict[str, Any],
    title_suffix: str = "",
):
    """Plot latency comparison between methods."""
    methods = ["Zero-shot", "Full pipeline"]
    lat_zero = zero_shot_results.get("avg_latency_sec", 0.0)
    lat_full = full_results.get("avg_latency_sec", 0.0)
    lat_values = [lat_zero, lat_full]

    plt.figure()
    x = np.arange(len(methods))
    plt.bar(x, lat_values)
    plt.xticks(x, methods)
    plt.ylabel("Avg latency (seconds/problem)")
    plt.title(f"Latency Comparison{title_suffix}")
    for i, v in enumerate(lat_values):
        offset = max(lat_values) * 0.02 if max(lat_values) > 0 else 0.05
        plt.text(i, v + offset, f"{v:.2f}", ha="center")
    plt.ylim(0, max(lat_values) * 1.3 if lat_values else 1)
    plt.show()


def plot_token_usage_comparison(
    zero_shot_results: Dict[str, Any],
    full_results: Dict[str, Any],
    title_suffix: str = "",
):
    """Plot token usage comparison between methods."""
    methods = ["Zero-shot", "Full pipeline"]
    tokens_zero = zero_shot_results.get("avg_tokens_per_problem", 0.0)
    tokens_full = full_results.get("avg_tokens_per_problem", 0.0)
    tok_values = [tokens_zero, tokens_full]

    plt.figure()
    x = np.arange(len(methods))
    plt.bar(x, tok_values)
    plt.xticks(x, methods)
    plt.ylabel("Avg tokens per problem (prompt + completion)")
    plt.title(f"Token Usage per Problem{title_suffix}")
    for i, v in enumerate(tok_values):
        offset = max(tok_values) * 0.02 if max(tok_values) > 0 else 5
        plt.text(i, v + offset, f"{v:.0f}", ha="center")
    plt.ylim(0, max(tok_values) * 1.3 if tok_values else 1)
    plt.show()


def plot_avg_attempts(full_results: Dict[str, Any], title_suffix: str = ""):
    """Plot average attempts needed for full pipeline."""
    avg_attempts = full_results.get("avg_attempts", 0.0)

    plt.figure()
    plt.bar(["Full pipeline"], [avg_attempts])
    plt.ylabel("Average attempts per problem")
    plt.title(f"Average Attempts Needed (Full Pipeline{title_suffix})")
    plt.text(0, avg_attempts + 0.02, f"{avg_attempts:.2f}", ha="center")
    plt.ylim(0, max(1.0, avg_attempts * 1.5))
    plt.show()


def plot_hallucination_rate(
    zero_shot_results: Dict[str, Any],
    full_results: Dict[str, Any],
    title_suffix: str = "",
):
    """Plot answer-level hallucination rates."""
    hall_zs = 1.0 - zero_shot_results.get("final_accuracy", 0.0)
    hall_fp = 1.0 - full_results.get("final_accuracy", 0.0)

    methods = ["Zero-shot", "Full pipeline"]
    hall_values_pct = [hall_zs * 100, hall_fp * 100]

    plt.figure()
    x = np.arange(len(methods))
    plt.bar(x, hall_values_pct)
    plt.xticks(x, methods)
    plt.ylabel("Hallucination rate (%)")
    plt.title(f"Answer-level Hallucination Rate on GSM8K{title_suffix}")
    for i, v in enumerate(hall_values_pct):
        plt.text(i, v + 1, f"{v:.1f}%", ha="center")
    plt.ylim(0, max(hall_values_pct) * 1.2 if hall_values_pct else 1)
    plt.show()

    print("Answer-level hallucination rates:")
    print(f"  Zero-shot     : {hall_zs*100:.2f}%")
    print(f"  Full pipeline : {hall_fp*100:.2f}%")


def plot_step_level_hallucination(full_results: Dict[str, Any]):
    """Plot step-level hallucination rate per attempt."""
    pass_rate_per_attempt = full_results.get("avg_pass_rate_per_attempt", [])

    if not pass_rate_per_attempt:
        print("No avg_pass_rate_per_attempt in full_results.")
        return

    attempts = np.arange(1, len(pass_rate_per_attempt) + 1)
    hall_step_per_attempt_pct = [(1.0 - p) * 100 for p in pass_rate_per_attempt]

    plt.figure()
    plt.plot(attempts, hall_step_per_attempt_pct, marker="o")
    plt.xticks(attempts)
    plt.xlabel("Attempt")
    plt.ylabel("Step-level hallucination rate (%)")
    plt.title("Step-level Hallucination Rate per Attempt (Full Pipeline)")
    for a, v in zip(attempts, hall_step_per_attempt_pct):
        plt.text(a, v + 1, f"{v:.1f}%", ha="center")
    plt.ylim(0, max(hall_step_per_attempt_pct) * 1.2 if hall_step_per_attempt_pct else 1)
    plt.show()

    overall_step_hall = 1.0 - float(np.mean(pass_rate_per_attempt))
    print(f"Approx overall step-level hallucination rate (full pipeline): {overall_step_hall*100:.2f}%")


def plot_all_comparisons(
    zero_shot_results: Dict[str, Any],
    full_results: Dict[str, Any],
    title_suffix: str = "",
):
    """Plot all comparison visualizations."""
    plot_accuracy_comparison(zero_shot_results, full_results, title_suffix)
    plot_accuracy_per_attempt(full_results)
    plot_pass_rate_per_attempt(full_results)
    plot_latency_comparison(zero_shot_results, full_results, title_suffix)
    plot_token_usage_comparison(zero_shot_results, full_results, title_suffix)
    plot_avg_attempts(full_results, title_suffix)
    plot_hallucination_rate(zero_shot_results, full_results, title_suffix)
    plot_step_level_hallucination(full_results)

