"""
Step Verification Module
Handles step-by-step verification of reasoning steps.
"""

import json
from typing import List, Dict, Any
from openai import OpenAI
from .config import VERIFIER_SYSTEM_PROMPT


class StepVerifier:
    """
    Verifies reasoning steps for mathematical correctness.
    Uses OpenAI API to verify each step individually.
    """

    def __init__(
        self,
        client: OpenAI,
        model: str = "gpt-4o-mini",
        system_prompt: str | None = None,
        max_steps_to_verify: int = 6,
    ):
        """
        Initialize step verifier.

        Args:
            client: OpenAI client instance
            model: Model name to use for verification
            system_prompt: Optional custom system prompt (defaults to config)
            max_steps_to_verify: Maximum number of steps to verify per attempt
        """
        self.client = client
        self.model = model
        self.system_prompt = system_prompt or VERIFIER_SYSTEM_PROMPT
        self.max_steps_to_verify = max_steps_to_verify
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    def verify_steps(
        self,
        problem: str,
        context: str,
        steps: List[str],
    ) -> List[Dict[str, Any]]:
        """
        Verify each reasoning step for correctness.

        Args:
            problem: Original problem statement
            context: Retrieved context/knowledge
            steps: List of reasoning steps to verify

        Returns:
            List of verification results, each with 'status' and 'explanation'
        """
        verifications = []
        accumulated = ""

        # Limit number of steps to verify to save latency
        steps_to_check = steps[: self.max_steps_to_verify]

        for i, step in enumerate(steps_to_check, 1):
            user_prompt = f"""Check if the current step is:
1. Mathematically correct
2. Logically follows from problem + previous steps + retrieved knowledge
3. Does not hallucinate obviously false facts (basic arithmetic / algebra is fine).

Problem: {problem}
Retrieved knowledge: {context}
Previous steps:
{accumulated}
Current step {i}: {step}

Respond ONLY with valid JSON:
{{"status": "PASS" or "FAIL", "explanation": "short reason"}}
"""

            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_prompt},
            ]

            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.0,
            )

            # Track token usage
            usage = getattr(response, "usage", None)
            if usage:
                self.total_prompt_tokens += getattr(usage, "prompt_tokens", 0)
                self.total_completion_tokens += getattr(usage, "completion_tokens", 0)

            text = response.choices[0].message.content or ""

            try:
                verif = json.loads(text)
            except Exception:
                verif = {"status": "FAIL", "explanation": "JSON parse failed"}

            verifications.append(verif)
            accumulated += f"Step {i}: {step}\n"

        return verifications

    def get_token_usage(self) -> Dict[str, int]:
        """Get total token usage statistics."""
        return {
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
        }

    def reset_token_counters(self):
        """Reset token counters."""
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

