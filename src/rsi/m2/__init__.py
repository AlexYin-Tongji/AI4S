"""Module 2 (M2): Candidate Hypothesis Generation, Prior Sandbox, Dedup, Critique & SHA-256 Preregistration."""

from rsi.m2.adversary import AdversarialCritic
from rsi.m2.deduplicator import (
    PriorShiftDeduplicator,
    jensen_shannon_divergence_bits,
    semantic_cosine_bilingual,
)
from rsi.m2.generator import HypothesisGenerator, normalize_draft_priors
from rsi.m2.pipeline import (
    DuplicateHypothesisError,
    M2HypothesisPipeline,
    MissingObjectiveError,
    ReviewRequiredError,
    SandboxValidationError,
)
from rsi.m2.prior_sandbox import DEFAULT_SYNTHETIC_PROBE_DESIGN, PriorSyntaxSandbox, audit_model_ast
from rsi.m2.prompts import seed_m2_evolve_blocks
from rsi.m2.schemas import (
    AdversarialCritiqueReport,
    CandidateDedupCheck,
    CritiqueFinding,
    DedupReport,
    HypothesisDraftItem,
    HypothesisSetDraft,
    M2RunRequest,
    PreregisteredHypothesisPackage,
    SandboxCheckResult,
)

__all__ = [
    "AdversarialCritic",
    "AdversarialCritiqueReport",
    "CandidateDedupCheck",
    "CritiqueFinding",
    "DEFAULT_SYNTHETIC_PROBE_DESIGN",
    "DedupReport",
    "DuplicateHypothesisError",
    "HypothesisDraftItem",
    "HypothesisGenerator",
    "HypothesisSetDraft",
    "M2HypothesisPipeline",
    "M2RunRequest",
    "MissingObjectiveError",
    "PriorShiftDeduplicator",
    "PriorSyntaxSandbox",
    "PreregisteredHypothesisPackage",
    "ReviewRequiredError",
    "SandboxCheckResult",
    "SandboxValidationError",
    "audit_model_ast",
    "jensen_shannon_divergence_bits",
    "normalize_draft_priors",
    "seed_m2_evolve_blocks",
    "semantic_cosine_bilingual",
]
