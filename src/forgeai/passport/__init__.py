"""Agent Passport: the final agent plus an honest, code-written quality report."""

from forgeai.passport.builder import STATIC_LIMITATIONS, build_passport
from forgeai.passport.models import Passport, RemainingFailure, VersionScore
from forgeai.passport.report import render_report

__all__ = [
    "STATIC_LIMITATIONS",
    "Passport",
    "RemainingFailure",
    "VersionScore",
    "build_passport",
    "render_report",
]
