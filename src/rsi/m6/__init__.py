"""Module 6 (M6): Outer-Loop Meta-Evolution (HGM Clade Selection & Dual-Set Non-Inferiority Gate)."""

from rsi.m6.evolution_engine import HGMCladeArchive, evaluate_dual_set_gate, paired_bootstrap_ci
from rsi.m6.pipeline import M6MetaEvolutionPipeline
from rsi.m6.schemas import (
    BenchmarkEvaluationScores,
    CladeSelectionScore,
    DomainRegressionResult,
    DualSetGateReport,
    M6EpochRequest,
    M6EpochResult,
    MutationProposalDraft,
    ScaffoldArchiveNode,
)

__all__ = [
    "BenchmarkEvaluationScores",
    "CladeSelectionScore",
    "DomainRegressionResult",
    "DualSetGateReport",
    "HGMCladeArchive",
    "M6EpochRequest",
    "M6EpochResult",
    "M6MetaEvolutionPipeline",
    "MutationProposalDraft",
    "ScaffoldArchiveNode",
    "evaluate_dual_set_gate",
    "paired_bootstrap_ci",
]
