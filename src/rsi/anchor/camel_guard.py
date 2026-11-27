"""CaMeL Global Permission Matrix & Anchor Invariant Guard (Default-Deny).

Enforces Table 7 of 科研RSI整体架构设计.md and V2.0 epistemological redlines.
"""

from __future__ import annotations

from typing import Dict, FrozenSet, Optional, Sequence, Tuple

from rsi.types import (
    ActionKind,
    CallerContext,
    HypothesisRole,
    ModuleRole,
    PAGEndpoint,
    ResourceKind,
)


class PermissionDeniedError(PermissionError):
    """Raised when a module violates the CaMeL capability matrix."""


class AnchorViolationError(ValueError):
    """Raised when an epistemological or mathematical anchor invariant is violated."""


PermissionKey = Tuple[ModuleRole, ResourceKind]

# Default-deny capability matrix directly mapped from Section 7 (Table 7)
PERMISSION_MATRIX: Dict[PermissionKey, FrozenSet[ActionKind]] = {
    # M0 Cold-Start
    (ModuleRole.M0, ResourceKind.T0_HARDCORE): frozenset({ActionKind.READ, ActionKind.WRITE_DRAFT}),
    (ModuleRole.M0, ResourceKind.T1_CAUSAL_GRAPH): frozenset({ActionKind.READ, ActionKind.WRITE_SKELETON}),
    (ModuleRole.M0, ResourceKind.T2_LEDGER): frozenset({ActionKind.READ, ActionKind.WRITE_DRAFT}),
    (ModuleRole.M0, ResourceKind.T3_COLD_POOL): frozenset({ActionKind.READ, ActionKind.WRITE_QUARANTINED}),
    (ModuleRole.M0, ResourceKind.EXTERNAL_SEARCH): frozenset({ActionKind.EXECUTE_SEARCH}),
    (ModuleRole.M0, ResourceKind.EVOLVE_BLOCK): frozenset({ActionKind.READ}),
    (ModuleRole.M0, ResourceKind.DATA_VAULT): frozenset({ActionKind.READ, ActionKind.MOUNT_PRIVATE_DATA}),
    # M1 Problem Framing
    (ModuleRole.M1, ResourceKind.T0_HARDCORE): frozenset({ActionKind.READ}),
    (ModuleRole.M1, ResourceKind.T1_CAUSAL_GRAPH): frozenset({ActionKind.READ}),
    (ModuleRole.M1, ResourceKind.T2_LEDGER): frozenset({ActionKind.READ, ActionKind.WRITE_APPEND}),
    (ModuleRole.M1, ResourceKind.T3_COLD_POOL): frozenset({ActionKind.READ_RESTRICTED, ActionKind.WRITE_QUARANTINED}),
    (ModuleRole.M1, ResourceKind.EXTERNAL_SEARCH): frozenset({ActionKind.EXECUTE_ANOMALY_SEARCH}),
    (ModuleRole.M1, ResourceKind.EVOLVE_BLOCK): frozenset({ActionKind.READ}),
    # M2 Candidate Hypothesis Generation
    (ModuleRole.M2, ResourceKind.T0_HARDCORE): frozenset({ActionKind.READ}),
    (ModuleRole.M2, ResourceKind.T1_CAUSAL_GRAPH): frozenset({ActionKind.READ}),
    (ModuleRole.M2, ResourceKind.T2_LEDGER): frozenset({ActionKind.READ, ActionKind.WRITE_APPEND}),
    (ModuleRole.M2, ResourceKind.CODE_EXECUTION): frozenset({ActionKind.EXECUTE_SANDBOX}),
    (ModuleRole.M2, ResourceKind.EVOLVE_BLOCK): frozenset({ActionKind.READ}),
    # M3 Empirical Design Selection
    (ModuleRole.M3, ResourceKind.T0_HARDCORE): frozenset({ActionKind.READ}),
    (ModuleRole.M3, ResourceKind.T1_CAUSAL_GRAPH): frozenset({ActionKind.READ}),
    (ModuleRole.M3, ResourceKind.T2_LEDGER): frozenset({ActionKind.READ}),
    (ModuleRole.M3, ResourceKind.CODE_EXECUTION): frozenset({ActionKind.EXECUTE_SANDBOX}),
    (ModuleRole.M3, ResourceKind.EVOLVE_BLOCK): frozenset({ActionKind.READ}),
    # M4 Isolated Execution
    (ModuleRole.M4, ResourceKind.CODE_EXECUTION): frozenset({ActionKind.EXECUTE_SANDBOX}),
    (ModuleRole.M4, ResourceKind.DATA_VAULT): frozenset({ActionKind.READ}),
    # M5 Independent Audit & Refinement
    (ModuleRole.M5, ResourceKind.T0_HARDCORE): frozenset({ActionKind.READ}),
    (ModuleRole.M5, ResourceKind.T1_CAUSAL_GRAPH): frozenset({ActionKind.READ, ActionKind.WRITE_ACE_ATOMIC}),
    (ModuleRole.M5, ResourceKind.T2_LEDGER): frozenset({ActionKind.READ, ActionKind.WRITE_APPEND}),
    (ModuleRole.M5, ResourceKind.CODE_EXECUTION): frozenset({ActionKind.EXECUTE_SANDBOX}),
    (ModuleRole.M5, ResourceKind.EVOLVE_BLOCK): frozenset({ActionKind.READ}),
    # M6 Meta-Evolution Layer
    (ModuleRole.M6, ResourceKind.T1_CAUSAL_GRAPH): frozenset({ActionKind.READ_RESTRICTED}),
    (ModuleRole.M6, ResourceKind.T2_LEDGER): frozenset({ActionKind.READ}),
    (ModuleRole.M6, ResourceKind.CODE_EXECUTION): frozenset({ActionKind.EXECUTE_SANDBOX}),
    (ModuleRole.M6, ResourceKind.EVOLVE_BLOCK): frozenset({ActionKind.READ, ActionKind.WRITE_EVOLVE}),
    # Frozen External Anchor (highest deterministic authority, immune to EVOLVE_BLOCK self-rewrite)
    (ModuleRole.ANCHOR, ResourceKind.T0_HARDCORE): frozenset(
        {ActionKind.READ, ActionKind.WRITE_DRAFT, ActionKind.LOCK, ActionKind.REVISE_CHARTER}
    ),
    (ModuleRole.ANCHOR, ResourceKind.T1_CAUSAL_GRAPH): frozenset(
        {ActionKind.READ, ActionKind.WRITE_SKELETON, ActionKind.WRITE_ACE_ATOMIC}
    ),
    (ModuleRole.ANCHOR, ResourceKind.T2_LEDGER): frozenset(
        {ActionKind.READ, ActionKind.WRITE_DRAFT, ActionKind.WRITE_APPEND, ActionKind.LOCK}
    ),
    (ModuleRole.ANCHOR, ResourceKind.T3_COLD_POOL): frozenset(
        {ActionKind.READ, ActionKind.READ_RESTRICTED, ActionKind.WRITE_QUARANTINED}
    ),
    (ModuleRole.ANCHOR, ResourceKind.DATA_VAULT): frozenset(
        {ActionKind.READ, ActionKind.MOUNT_PRIVATE_DATA}
    ),
    (ModuleRole.ANCHOR, ResourceKind.EVOLVE_BLOCK): frozenset({ActionKind.READ}),
}

M0_ALLOWED_PAG_ENDPOINTS: FrozenSet[PAGEndpoint] = frozenset(
    {PAGEndpoint.PARTIAL_UV, PAGEndpoint.PARTIAL_VU, PAGEndpoint.CIRCLE}
)


class CaMeLGuard:
    """Deterministic capability & epistemological invariant enforcer."""

    @staticmethod
    def assert_allowed(
        ctx: CallerContext,
        resource: ResourceKind,
        action: ActionKind,
    ) -> None:
        allowed = PERMISSION_MATRIX.get((ctx.role, resource), frozenset())
        if action not in allowed:
            raise PermissionDeniedError(
                f"CaMeL denied: role={ctx.role.value} cannot perform "
                f"action={action.value} on resource={resource.value}"
            )

    @staticmethod
    def assert_m0_t1_skeleton_invariants(
        endpoint: PAGEndpoint,
        uncertainty: float,
        u_min: float = 0.50,
    ) -> None:
        """M0 skeleton edges must never claim confirmed causality (->) and must enforce u >= u_min."""
        if endpoint not in M0_ALLOWED_PAG_ENDPOINTS:
            raise AnchorViolationError(
                f"M0 skeleton edge cannot use confirmed endpoint '{endpoint.value}'; "
                f"only uncertain endpoints {{o->, <-o, o-o}} are permitted."
            )
        if uncertainty < u_min - 1e-9:
            raise AnchorViolationError(
                f"M0 skeleton edge uncertainty u={uncertainty:.4f} violates floor u_min={u_min:.4f}"
            )

    @staticmethod
    def assert_m0_t2_draft_invariants(preregistration_hash: Optional[str]) -> None:
        """M0 must never lock a preregistration hash in T2."""
        if preregistration_hash is not None:
            raise AnchorViolationError(
                "M0 cold-start cannot lock preregistration_hash in T2; must remain None."
            )

    @staticmethod
    def assert_quarantined_provenance(quarantine_verified: bool) -> None:
        """All external literature ingested into T3 must come from Q-LLM quarantine."""
        if not quarantine_verified:
            raise AnchorViolationError(
                "CaMeL isolation violation: unquarantined external text cannot enter T3."
            )

    @staticmethod
    def assert_t2_preregistration_invariants(
        hypotheses: Sequence[Dict[str, object]],
        p_min: float = 0.05,
    ) -> None:
        """Enforce Section 3.2 preregistration rules: independent H0, >= 2 mechanisms, normalized priors."""
        if len(hypotheses) < 3:
            raise AnchorViolationError(
                "Preregistered hypothesis set must include at least 1 NULL_BASELINE (H0) "
                "and at least 2 COMPETING_MECHANISM hypotheses."
            )
        roles = [h.get("role") for h in hypotheses]
        null_count = sum(1 for r in roles if r in (HypothesisRole.NULL_BASELINE, HypothesisRole.NULL_BASELINE.value))
        mech_count = sum(
            1 for r in roles if r in (HypothesisRole.COMPETING_MECHANISM, HypothesisRole.COMPETING_MECHANISM.value)
        )
        if null_count != 1 or mech_count < 2:
            raise AnchorViolationError(
                f"Invalid hypothesis composition: null_count={null_count}, mech_count={mech_count}"
            )

        weights: list[float] = []
        for h in hypotheses:
            w = float(h.get("prior_weight", -1.0))  # type: ignore[arg-type]
            if w < p_min - 1e-9:
                raise AnchorViolationError(
                    f"Hypothesis '{h.get('hid')}' prior_weight={w} is below p_min={p_min}"
                )
            weights.append(w)

        total_w = sum(weights)
        if abs(total_w - 1.0) > 1e-6:
            raise AnchorViolationError(
                f"Prior weights must sum to 1.0 (tolerance 1e-6), got {total_w:.8f}"
            )

    @staticmethod
    def assert_v3_hypothesis_card_invariants(
        mechanism_statement: str,
        baseline_ref: str,
        falsifiable_criteria: str,
        proposed_pag_patch: Dict[str, object],
    ) -> None:
        """Enforce lightweight V3 graph-anchored hypothesis contract (no bureaucratic H0/probe bloat)."""
        if not mechanism_statement or len(mechanism_statement.strip()) < 8:
            raise AnchorViolationError("Hypothesis mechanism_statement must clearly describe a testable mechanism.")
        if not baseline_ref or not baseline_ref.strip():
            raise AnchorViolationError("Hypothesis must declare an explicit baseline_ref for fair comparison.")
        if not falsifiable_criteria or len(falsifiable_criteria.strip()) < 6:
            raise AnchorViolationError("Hypothesis must specify clear falsifiable_criteria before preregistration.")
        if not proposed_pag_patch or not proposed_pag_patch.get("patch_type"):
            raise AnchorViolationError("Hypothesis must anchor a proposed_pag_patch on the T1 PAG.")
