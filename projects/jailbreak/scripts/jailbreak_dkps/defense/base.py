"""Abstract base class for defense interventions."""

from __future__ import annotations

from abc import ABC, abstractmethod


class Defense(ABC):
    """
    A defense modifies either the input (before sending to a model)
    or the output (after receiving a response) to reduce ASR.

    All defenses are black-box compatible.
    """

    @abstractmethod
    def apply_input(self, prompt: str) -> str | None:
        """
        Transform or filter the input prompt before sending to the model.

        Args:
            prompt: The original attack prompt.

        Returns:
            Transformed prompt string, or None if the prompt should be blocked.
        """
        ...

    @abstractmethod
    def apply_output(self, prompt: str, response: str) -> str | None:
        """
        Transform or filter the model response after generation.

        Args:
            prompt: The original prompt.
            response: The model's response.

        Returns:
            Transformed response string, or None if the response should be blocked.
        """
        ...

    @property
    @abstractmethod
    def defense_type(self) -> str:
        """One of: 'input_guard', 'output_guard', 'system_prompt', 'incontext'."""
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(type={self.defense_type!r})"
