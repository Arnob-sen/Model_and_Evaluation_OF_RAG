"""
Configuration constants and default settings
"""

# Default model settings
DEFAULT_LLM_MODEL = "gpt-4o-mini"
DEFAULT_VERIFIER_MODEL = "gpt-4o-mini"

# Retrieval settings
DEFAULT_INITIAL_RETRIEVE_K = 20
DEFAULT_RERANK_K = 5

# Feedback loop settings
DEFAULT_MAX_FEEDBACK_LOOPS = 2
DEFAULT_TARGET_PASS_RATE = 0.9
DEFAULT_MAX_STEPS_TO_VERIFY = 6

# System prompts
LLM_SYSTEM_PROMPT = (
    "You are an expert mathematician. Solve problems step by step using your own "
    "mathematical knowledge. The retrieved notes may help; if they contain relevant "
    "formulas or facts, stay consistent with them. Be precise and avoid unnecessary verbosity. "
    "Always return valid JSON with the requested schema."
)

VERIFIER_SYSTEM_PROMPT = (
    "You are a careful mathematical verifier. You judge whether each step is "
    "mathematically correct and logically consistent with previous steps and the retrieved "
    "knowledge. Do NOT mark a step as FAIL just because it rephrases earlier content or "
    "skips trivial algebra. Only mark FAIL when there is a real mathematical error or a "
    "contradiction. Always return valid JSON."
)

