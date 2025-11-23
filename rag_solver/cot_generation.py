"""
Chain of Thought (CoT) Generation Module
Handles step-by-step solution generation using LLM.
"""

import json
from typing import Dict, Any, Optional
from openai import OpenAI
from .config import LLM_SYSTEM_PROMPT


class CoTGenerator:
    """
    Generates step-by-step solutions using Chain of Thought reasoning.
    Uses OpenAI API to generate structured JSON responses.
    """

    def __init__(
        self,
        client: OpenAI,
        model: str = "gpt-4o-mini",
        system_prompt: str | None = None,
    ):
        """
        Initialize CoT generator.

        Args:
            client: OpenAI client instance
            model: Model name to use for generation
            system_prompt: Optional custom system prompt (defaults to config)
        """
        self.client = client
        self.model = model
        self.system_prompt = system_prompt or LLM_SYSTEM_PROMPT
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    def generate_solution(
        self,
        problem: str,
        context: str,
        feedback: str | None = None,
    ) -> Dict[str, Any]:
        """
        Generate step-by-step solution for a problem.

        Args:
            problem: Problem statement
            context: Retrieved context/knowledge
            feedback: Optional feedback from previous attempts

        Returns:
            Dictionary with 'reasoning_steps' and 'final_answer' keys
        """
        user_prompt = f"""Solve the following math word problem step by step.

You may use your own mathematical knowledge. The retrieved notes below are additional hints;
if any formula or fact there is relevant, make sure your solution is consistent with it.

Retrieved knowledge:
{context}

Problem:
{problem}
{"\nPrevious attempt had issues – you MUST fix these errors:\n" + feedback if feedback else ""}

Output ONLY valid JSON with exactly these keys:
{{"reasoning_steps": list of strings, "final_answer": string}}

Example:
{{"reasoning_steps": ["First...", "Then 2 + 2 = 4", "..."], "final_answer": "4"}}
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
            return json.loads(text)
        except Exception:
            # Fallback if JSON parsing fails
            return {"reasoning_steps": [text.strip()], "final_answer": "unknown"}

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

