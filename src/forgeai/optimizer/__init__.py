"""Critic-optimizer loop: evidence-based diagnosis, targeted patches, rollback."""

from forgeai.optimizer.ablation import AblationReport, ToolAblation, ablate_tools
from forgeai.optimizer.diagnosis import diagnose, plan_fixes
from forgeai.optimizer.loop import (
    Evaluator,
    OptimizationResult,
    compare_results,
    make_evaluator,
    optimize,
)
from forgeai.optimizer.models import (
    FIXABLE,
    CriticPatch,
    Diagnosis,
    IterationLog,
    OptimizationLog,
    Patch,
)
from forgeai.optimizer.patches import (
    PRECISION,
    STRICT_GROUNDING,
    critic_patch,
    hallucination_patch,
    prompt_defect_patch,
    retrieval_patch,
)

__all__ = [
    "FIXABLE",
    "PRECISION",
    "STRICT_GROUNDING",
    "CriticPatch",
    "Diagnosis",
    "Evaluator",
    "IterationLog",
    "OptimizationLog",
    "OptimizationResult",
    "Patch",
    "compare_results",
    "critic_patch",
    "diagnose",
    "hallucination_patch",
    "make_evaluator",
    "optimize",
    "plan_fixes",
    "prompt_defect_patch",
    "retrieval_patch",
    "AblationReport",
    "ToolAblation",
    "ablate_tools",
]
