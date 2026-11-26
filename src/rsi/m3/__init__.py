"""Module 3 (M3): Empirical Design Selection with Dual-Track BOED EIG Engine."""

from rsi.m3.boed_engine import DualTrackBOEDEngine, compute_discrete_model_eig_bits
from rsi.m3.pipeline import (
    M3DesignSelectionPipeline,
    MissingPreregistrationError,
    NoFeasibleDesignError,
    ProtocolStore,
)
from rsi.m3.prompts import seed_m3_evolve_blocks
from rsi.m3.schemas import (
    DesignCandidateBatch,
    EmpiricalDesignCandidate,
    M3RunRequest,
    ScoredDesignCandidate,
    SignedEmpiricalProtocol,
)

__all__ = [
    "DesignCandidateBatch",
    "DualTrackBOEDEngine",
    "EmpiricalDesignCandidate",
    "M3DesignSelectionPipeline",
    "M3RunRequest",
    "MissingPreregistrationError",
    "NoFeasibleDesignError",
    "ProtocolStore",
    "ScoredDesignCandidate",
    "SignedEmpiricalProtocol",
    "compute_discrete_model_eig_bits",
    "seed_m3_evolve_blocks",
]
