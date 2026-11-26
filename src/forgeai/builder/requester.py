"""Who answers the interviewer's questions.

ConsoleRequester  -> a human types answers (Enter accepts the suggested default)
StandInRequester  -> unattended mode: accepts every default and records it as an ASSUMPTION
ScriptedRequester -> fixed answers, for tests
"""

from collections.abc import Callable
from typing import Protocol

from forgeai.builder.models import ClarifyingQuestion, QAPair


class Requester(Protocol):
    def answer(self, question: ClarifyingQuestion) -> QAPair: ...


class StandInRequester:
    """Costs zero tokens: the interviewer already wrote a best-guess default."""

    def answer(self, question: ClarifyingQuestion) -> QAPair:
        return QAPair(question=question.question, answer=question.default_answer, assumed=True)


class ScriptedRequester:
    """Answers from a list; falls back to the default (as an assumption) when the list runs out."""

    def __init__(self, answers: list[str]) -> None:
        self._answers = list(answers)

    def answer(self, question: ClarifyingQuestion) -> QAPair:
        if self._answers:
            return QAPair(question=question.question, answer=self._answers.pop(0), assumed=False)
        return QAPair(question=question.question, answer=question.default_answer, assumed=True)


class ConsoleRequester:
    """Interactive CLI dialogue (the assignment says a CLI dialogue is fine)."""

    def __init__(
        self,
        input_fn: Callable[[str], str] = input,
        print_fn: Callable[[str], None] = print,
    ) -> None:
        self._input = input_fn
        self._print = print_fn

    def answer(self, question: ClarifyingQuestion) -> QAPair:
        self._print(f"\n? {question.question}")
        self._print(f"  (why: {question.why})")
        self._print(f"  [press Enter to accept: {question.default_answer}]")
        reply = self._input("> ").strip()
        # Pressing Enter is still a HUMAN decision, so it is not an assumption
        return QAPair(
            question=question.question, answer=reply or question.default_answer, assumed=False
        )
