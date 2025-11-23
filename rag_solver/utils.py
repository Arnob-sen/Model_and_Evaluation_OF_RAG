"""
Utility functions for answer normalization and correctness checking
"""

import re
from typing import Tuple


def extract_gsm8k_gold_answer(answer_text: str) -> str:
    """Extract the final answer from GSM8K answer format."""
    if "####" in answer_text:
        answer_text = answer_text.split("####")[-1]
    return answer_text.strip()


def normalize_answer(s: str) -> str:
    """Normalize answer string for comparison."""
    s = s.replace(",", " ").strip()
    m = re.search(r"-?\d+(\.\d+)?", s)
    if m:
        return m.group(0)
    return s.lower()


def is_correct(pred: str, gold: str) -> bool:
    """Check if predicted answer matches gold answer after normalization."""
    return normalize_answer(pred) == normalize_answer(gold)

