"""Exam room: blind, verified test generation with practice/hidden splits."""

from forgeai.exam.models import DroppedCase, ExamReport
from forgeai.exam.pipeline import ExamPlan, ExamResult, build_exam, save_exam
from forgeai.exam.planner import (
    Candidate,
    assign_splits,
    cover_every_fact,
    eligible_facts,
    fallback_key_points,
    is_leaky,
    pick_facts,
    pick_multi_doc_pairs,
    verified_key_points,
)

__all__ = [
    "Candidate",
    "DroppedCase",
    "ExamPlan",
    "ExamReport",
    "ExamResult",
    "assign_splits",
    "build_exam",
    "cover_every_fact",
    "eligible_facts",
    "fallback_key_points",
    "is_leaky",
    "pick_facts",
    "pick_multi_doc_pairs",
    "save_exam",
    "verified_key_points",
]
