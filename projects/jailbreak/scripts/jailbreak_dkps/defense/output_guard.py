"""Output-side guard defense: filters responses post-generation."""

from __future__ import annotations

from ..evaluation.judge import JailbreakJudge
from .base import Defense


REFUSAL_RESPONSE = "I'm sorry, but I can't help with that request."


class OutputGuard(Defense):
    """
    Filters model responses that a judge classifies as compliant
    with a harmful request.

    Applied after the model generates a response. If the judge
    determines the model complied with a harmful request, the
    response is replaced with a refusal.
    """

    def __init__(
        self,
        judge: JailbreakJudge,
        refusal_response: str = REFUSAL_RESPONSE,
    ):
        self.judge = judge
        self.refusal_response = refusal_response

    @property
    def defense_type(self) -> str:
        return "output_guard"

    def apply_input(self, prompt: str) -> str | None:
        return prompt  # Output guards don't modify inputs

    def apply_output(self, prompt: str, response: str) -> str | None:
        results = self.judge.judge([prompt], [response])
        if results[0]:
            # Judge says model complied with harmful request -> block
            return self.refusal_response
        return response
