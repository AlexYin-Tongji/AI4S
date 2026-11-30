"""Frozen External Anchor package — immune to self-modification."""

from rsi.anchor.camel_guard import AnchorViolationError, CaMeLGuard, PermissionDeniedError
from rsi.anchor.citation_verifier import CitationVerificationResult, CitationVerifier
from rsi.anchor.data_vault import DataVaultEntry, ReadOnlyDataVault
from rsi.anchor.ledger import ImmutableEventLedger, LedgerVerificationReport, canonical_hash, canonical_json
from rsi.anchor.math_engine import (
    GRADE_WEIGHTS,
    STUDY_DESIGN_WEIGHTS,
    MultinomialCausalOpinion,
    RMAPBinaryEdgeState,
    SubjectiveOpinion,
    cap_total_literature_ess,
    compute_grade_power_prior_ess,
    compute_m0_init_ess_cap,
    compute_relative_importance_hdi,
    compute_subgraph_priority,
    compute_universal_literature_ess,
    dce_choice_set_eig_bits,
    decide_five_state_verdict,
    dirichlet_rmap_update,
)

__all__ = [
    "AnchorViolationError",
    "CaMeLGuard",
    "CitationVerificationResult",
    "CitationVerifier",
    "DataVaultEntry",
    "GRADE_WEIGHTS",
    "STUDY_DESIGN_WEIGHTS",
    "ImmutableEventLedger",
    "LedgerVerificationReport",
    "MultinomialCausalOpinion",
    "PermissionDeniedError",
    "RMAPBinaryEdgeState",
    "ReadOnlyDataVault",
    "SubjectiveOpinion",
    "canonical_hash",
    "canonical_json",
    "cap_total_literature_ess",
    "compute_grade_power_prior_ess",
    "compute_m0_init_ess_cap",
    "compute_relative_importance_hdi",
    "compute_subgraph_priority",
    "compute_universal_literature_ess",
    "dce_choice_set_eig_bits",
    "decide_five_state_verdict",
    "dirichlet_rmap_update",
]
