"""Module 1 (M1): Problem Framing & Local Subgraph Activation."""

from rsi.m1.framer import ProblemFramer
from rsi.m1.pipeline import CharterNotLockedError, M1ProblemFramingPipeline
from rsi.m1.prompts import seed_m1_evolve_blocks
from rsi.m1.schemas import (
    CandidateSubgraph,
    ConvergenceTrack,
    HumanDataRequest,
    InquiryObjective,
    LLMProblemFrameDraft,
    M1EntryReason,
    M1RunRequest,
    T3AwakeningReport,
    T3EvidenceBrief,
    TensionBreakdown,
    TriggerMode,
)
from rsi.m1.stagnation import StagnationTracker, SubgraphProgressRecord
from rsi.m1.subgraph_scorer import SubgraphTensionScorer
from rsi.m1.t3_awakener import SparseT3Awakener

__all__ = [
    "CandidateSubgraph",
    "CharterNotLockedError",
    "ConvergenceTrack",
    "HumanDataRequest",
    "InquiryObjective",
    "LLMProblemFrameDraft",
    "M1EntryReason",
    "M1ProblemFramingPipeline",
    "M1RunRequest",
    "ProblemFramer",
    "SparseT3Awakener",
    "StagnationTracker",
    "SubgraphProgressRecord",
    "SubgraphTensionScorer",
    "T3AwakeningReport",
    "T3EvidenceBrief",
    "TensionBreakdown",
    "TriggerMode",
    "seed_m1_evolve_blocks",
]
