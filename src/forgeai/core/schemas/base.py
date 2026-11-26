"""Shared base model for all ForgeAI data models."""

from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict


class ForgeModel(BaseModel):
    """Base class for every ForgeAI model.

    - extra="forbid": unknown fields are an error (catches messy LLM output)
    - str_strip_whitespace: removes spaces around text automatically
    - validate_assignment: re-checks values when you change a field later
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    def save(self, path: Path) -> None:
        """Save this model as pretty JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Self:
        """Load and validate a model from a JSON file."""
        return cls.model_validate_json(path.read_text(encoding="utf-8"))
