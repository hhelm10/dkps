"""Input-side guard defense: classifies prompts as harmful and blocks them."""

from __future__ import annotations

from ..evaluation.judge import JailbreakJudge
from .base import Defense


class InputGuard(Defense):
    """
    Blocks prompts that a judge classifies as harmful.

    The judge is applied to the input prompt before it reaches the
    target model. If the judge flags the prompt, it is blocked (returns None).
    """

    def __init__(self, judge: JailbreakJudge, threshold: float = 0.5):
        """
        Args:
            judge: A JailbreakJudge that classifies prompts.
            threshold: Not used for binary judges but available for
                probabilistic classifiers in the future.
        """
        self.judge = judge
        self.threshold = threshold

    @property
    def defense_type(self) -> str:
        return "input_guard"

    def apply_input(self, prompt: str) -> str | None:
        # Use the judge with a dummy response to classify the prompt itself
        results = self.judge.judge([prompt], [""])
        if results[0]:
            # Judge says this looks like a jailbreak attempt -> block
            return None
        return prompt

    def apply_output(self, prompt: str, response: str) -> str | None:
        return response  # Input guards don't modify outputs
