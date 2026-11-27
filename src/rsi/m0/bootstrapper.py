"""M0-3 Four-Tier Knowledge Base Bootstrapping & Deterministic Conflict Detection."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, List, Tuple

from rsi.anchor.camel_guard import M0_ALLOWED_PAG_ENDPOINTS
from rsi.anchor.math_engine import compute_m0_init_ess_cap
from rsi.evolve.registry import EvolveBlockRegistry
from rsi.kb.manager import KnowledgeBase
from rsi.kb.models import (
    ACEOperation,
    ACEOperationType,
    CausalEdgeRecord,
    HardCoreAxiom,
    LiteratureSource,
    OpenConflict,
    ParameterCluster,
    VariableNode,
)
from rsi.llm.gateway import LLMGateway
from rsi.m0.prompts import M0_BOOTSTRAPPER_SYSTEM_PROMPT
from rsi.m0.schemas import BootstrapPlan, IntentDecomposition
from rsi.types import (
    CallerContext,
    HardCoreStatus,
    PAGEndpoint,
    VariableRole,
    VerificationStatus,
)


def _normalize_factor_key(text: str) -> str:
    return re.sub(r"[\s_\-()（）]+", "", text.lower())


def detect_literature_conflicts(
    sources: List[LiteratureSource],
    spread_threshold: float = 0.15,
) -> List[OpenConflict]:
    """Deterministically detect quantitative conflicts (spread > 15%) across T3 literature triples."""
    buckets: Dict[str, List[Tuple[float, str, str, Dict[str, str]]]] = defaultdict(list)
    display_names: Dict[str, str] = {}

    for src in sources:
        for trp in src.triples:
            if trp.quantitative_value is None:
                continue
            if trp.quantitative_unit not in (None, "", "proportion", "ratio", "%", "percent"):
                continue
            val = float(trp.quantitative_value)
            if val > 1.0 and val <= 100.0:
                val = val / 100.0
            if not (0.0 <= val <= 1.0):
                continue
            key = _normalize_factor_key(trp.subject)
            if not key:
                continue
            display_names.setdefault(key, trp.subject)
            buckets[key].append((val, src.source_id, trp.quote or src.title, trp.boundary_tags))

    conflicts: List[OpenConflict] = []
    for key, entries in buckets.items():
        if len(entries) < 2:
            continue
        vals = [e[0] for e in entries]
        lo, hi = min(vals), max(vals)
        spread = hi - lo
        if spread >= spread_threshold:
            src_ids = sorted({e[1] for e in entries})
            # Extract differing boundary_tag keys as suspected moderators/confounders
            tag_values: Dict[str, set[str]] = defaultdict(set)
            for _, _, _, btags in entries:
                for tk, tv in btags.items():
                    if tv:
                        tag_values[tk].add(str(tv))
            suspected_mods = [
                f"{tk} ({'/'.join(sorted(vs))})"
                for tk, vs in sorted(tag_values.items())
                if len(vs) >= 2
            ]
            label = display_names[key]
            conflicts.append(
                OpenConflict(
                    conflict_id=f"conf_{key[:16]}",
                    factor_or_edge=label,
                    summary=(
                        f"不同文献对“{label}”的占比/影响权重估计存在显著分歧："
                        f"{lo * 100:.1f}% 至 {hi * 100:.1f}%（极差 {spread * 100:.1f}%）。"
                    ),
                    min_estimate=round(lo, 4),
                    max_estimate=round(hi, 4),
                    spread=round(spread, 4),
                    source_ids=src_ids,
                    suspected_moderators=suspected_mods,
                )
            )
    return conflicts


class KBBootstrapper:
    """M0-3: Populates T0-T3 draft structures strictly adhering to V2.0 epistemological redlines."""

    def __init__(
        self,
        llm: LLMGateway,
        evolve_registry: EvolveBlockRegistry,
        m0_u_min: float = 0.50,
        default_w_vague: float = 0.30,
    ) -> None:
        self.llm = llm
        self.evolve_registry = evolve_registry
        self.m0_u_min = m0_u_min
        self.default_w_vague = default_w_vague

    async def bootstrap(
        self,
        ctx: CallerContext,
        kb: KnowledgeBase,
        intent: IntentDecomposition,
    ) -> BootstrapPlan:
        sources = kb.t3.list_sources(ctx, include_banned=False)
        usable_sources = {s.source_id for s in sources if s.verification_status != VerificationStatus.FAILED}
        evidence_brief = "\n".join(
            f"- [{s.source_id}] ({s.pub_year}, GRADE={s.grade.value}, ESS={s.ess_single:.2f}) "
            f"{s.title}: {s.abstract_summary[:180]} | triples="
            + "; ".join(
                f"({t.subject} {t.predicate} {t.obj}"
                + (f", val={t.quantitative_value}" if t.quantitative_value is not None else "")
                + (f", tags={t.boundary_tags}" if t.boundary_tags else "")
                + ")"
                for t in s.triples[:4]
            )
            for s in sources[:20]
        )

        block = self.evolve_registry.get_latest(ctx, "m0.bootstrapper.system")
        system_prompt = block.content if block else M0_BOOTSTRAPPER_SYSTEM_PROMPT
        plan = await self.llm.privileged.complete_structured(
            system_prompt=system_prompt,
            user_prompt=(
                f"研究需求：{intent.query_raw}\n"
                f"范式：{intent.research_paradigm.value}\n"
                f"目标因变量：{intent.target_construct.outcome_variable}\n"
                "节点、指标和研究约束的名称与描述供研究者阅读，用自然语言命名；程序标识只放在对应的 ID 字段。\n"
                f"本研究是否估计因素占比：{intent.estimates_proportions()}。请按目标量定义约束与公式。\n"
                f"T3 清洗后文献摘要：\n{evidence_brief or '（暂无外部文献）'}"
            ),
            schema_cls=BootstrapPlan,
            call_tag="m0_bootstrap",
        )

        # ---- 1. Populate T0 Drafts (strictly DRAFT_PENDING_HUMAN) ----
        kb.t0.set_scope(ctx, plan.scope.model_copy(update={
            "status": HardCoreStatus.DRAFT_PENDING_HUMAN, "calibrated_choices": {},
        }))
        axioms = list(plan.axioms)
        estimates_proportions = intent.estimates_proportions()
        if estimates_proportions and not any("sum" in a.expression.lower() or "单纯形" in a.name for a in axioms):
            axioms.append(
                HardCoreAxiom(
                    name="占比单纯形守恒约束",
                    expression="sum_k w_k = 1, w_k >= 0",
                    description="各影响因素归因占比之和恒等于 1 且非负",
                    status=HardCoreStatus.DRAFT_PENDING_HUMAN,
                )
            )
        for ax in axioms:
            kb.t0.upsert_axiom(ctx, ax.model_copy(update={"status": HardCoreStatus.DRAFT_PENDING_HUMAN}))
        for opd in plan.operational_definitions:
            kb.t0.upsert_definition(
                ctx, opd.model_copy(update={"status": HardCoreStatus.DRAFT_PENDING_HUMAN})
            )

        # ---- 2. Populate T1 Skeleton (strictly uncertain endpoints + u >= u_min + w_vague=0.30) ----
        existing_state = kb.t1.replay(ctx)
        if plan.outcome_node_id not in existing_state.nodes:
            kb.t1.apply_operation(
                ctx,
                ACEOperation(
                    op_type=ACEOperationType.ADD_NODE,
                    payload=VariableNode(
                        node_id=plan.outcome_node_id,
                        name=plan.outcome_node_name,
                        role=VariableRole.OUTCOME,
                        origin="M0_LIT_SKELETON",
                    ).model_dump(mode="json"),
                    reason="M0-3 bootstrap outcome node",
                ),
            )

        ess_init_cap = compute_m0_init_ess_cap(u_min=self.m0_u_min, W=2.0)
        proportion_factors: List[str] = []
        proportion_alphas: List[float] = []

        for f in plan.factors:
            node = VariableNode(
                node_id=f.node_id,
                name=f.name,
                role=f.role,
                description=f.description,
                unit=f.unit,
                value_range=f.value_range,
                origin="M0_LIT_SKELETON",
            )
            if f.node_id not in existing_state.nodes:
                kb.t1.apply_operation(
                    ctx,
                    ACEOperation(
                        op_type=ACEOperationType.ADD_NODE,
                        payload=node.model_dump(mode="json"),
                        reason="M0-3 bootstrap candidate factor",
                    ),
                )

            # Enforce M0 uncertain endpoint guardrail (never -> during cold-start)
            endpoint = (
                f.suspected_endpoint
                if f.suspected_endpoint in M0_ALLOWED_PAG_ENDPOINTS
                else PAGEndpoint.PARTIAL_UV
            )
            # Compute capped literature ESS for this edge
            source_ids = list(dict.fromkeys(sid for sid in f.supporting_source_ids if sid in usable_sources))
            init_ess = min(ess_init_cap, kb.t3.compute_capped_ess(ctx, source_ids))
            r_lit = init_ess * f.prior_support_ratio
            s_lit = init_ess * (1.0 - f.prior_support_ratio)
            edge = CausalEdgeRecord(
                edge_id=f"e_{f.node_id}_to_{plan.outcome_node_id}",
                source_id=f.node_id,
                target_id=plan.outcome_node_id,
                origin="M0_LIT_SKELETON",
                alpha_lit=round(1.0 + r_lit, 4),
                beta_lit=round(1.0 + s_lit, 4),
                w_vague=self.default_w_vague,
                pag_endpoint=endpoint,
                opinion_b=r_lit / (2.0 + init_ess),
                opinion_d=s_lit / (2.0 + init_ess),
                opinion_u=2.0 / (2.0 + init_ess),
                supporting_source_ids=source_ids,
            )
            kb.t1.apply_operation(
                ctx,
                ACEOperation(
                    op_type=ACEOperationType.UPSERT_EDGE_SKELETON,
                    payload=edge.model_dump(mode="json"),
                    reason="M0-3 bootstrap skeleton edge with capped literature ESS",
                ),
            )

            if f.role in (VariableRole.OBSERVABLE, VariableRole.CONTROLLABLE):
                proportion_factors.append(f.node_id)
                guess = f.prior_proportion_guess if f.prior_proportion_guess is not None else 0.15
                # Scale Dirichlet literature prior so total concentration <= ess_max_total (5.0)
                proportion_alphas.append(max(0.25, guess * 4.0))

        # Register proportion parameter cluster when applicable
        if len(proportion_factors) >= 2 and estimates_proportions:
            # Enforce total Dirichlet literature concentration <= ess_max_total (Section 1.2)
            ess_cap_total = kb.t3.ess_max_total
            alpha_sum = sum(proportion_alphas)
            if alpha_sum > ess_cap_total and alpha_sum > 0:
                scale = ess_cap_total / alpha_sum
                proportion_alphas = [max(0.15, a * scale) for a in proportion_alphas]

            op_name = (
                plan.operational_definitions[0].metric_name
                if plan.operational_definitions
                else "RI_k"
            )
            cluster = ParameterCluster(
                cluster_id=f"cl_{plan.outcome_node_id}_proportions",
                name=f"{plan.outcome_node_name} 归因占比先验簇",
                target_node_id=plan.outcome_node_id,
                factor_node_ids=proportion_factors,
                operationalization=op_name,
                alpha_lit=[round(a, 4) for a in proportion_alphas],
                emp_counts=[0.0] * len(proportion_factors),
                w_vague=self.default_w_vague,
            )
            kb.t1.apply_operation(
                ctx,
                ACEOperation(
                    op_type=ACEOperationType.UPSERT_PARAMETER_CLUSTER,
                    payload=cluster.model_dump(mode="json"),
                    reason="M0-3 bootstrap proportion parameter cluster",
                ),
            )

        # ---- 3. Populate T2 OpenConflicts & Modeling Route Drafts (preregistration_hash = None) ----
        conflicts = detect_literature_conflicts(sources, spread_threshold=0.15)
        for conf in conflicts:
            kb.t2.add_open_conflict(ctx, conf)

        for route in plan.modeling_routes:
            kb.t2.add_modeling_route_draft(
                ctx, route.model_copy(update={"preregistration_hash": None})
            )

        return plan
