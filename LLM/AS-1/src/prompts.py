"""Evaluation prompts shared by every part of the assignment.

The three baseline prompts are reused unchanged for the adapter comparison (Part B3) and the
decoding and speculative-decoding benchmarks (Part C), so differences come from the model or the
inference settings and never from the prompt wording.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalPrompt:
    """One fixed evaluation prompt."""

    prompt_id: str
    topic: str  # knowledge area, for reporting only
    text: str


EVALUATION_PROMPTS: tuple[EvalPrompt, ...] = (
    EvalPrompt(
        "P1",
        "SOLID principles",
        "Explain the Dependency Inversion Principle (DIP). Why is it important in software design?",
    ),
    EvalPrompt(
        "P2",
        "OO design patterns",
        "Compare the Factory Pattern and Strategy Pattern. Explain their differences and provide a "
        "simple software design example.",
    ),
    EvalPrompt(
        "P3",
        "Clean code and design best practices",
        "Consider a software module where a high-level business logic class directly depends on "
        "multiple low-level implementation classes. Identify the design problem and recommend an "
        "appropriate improvement.",
    ),
)
