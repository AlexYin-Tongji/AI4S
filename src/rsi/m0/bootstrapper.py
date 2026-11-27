"""M0-3 Bottom-Up Four-Tier KB Bootstrapping (T3 PaperCards -> T1 Multi-Hop PAG -> T0 Charter -> T2 Issues)."""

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
    ClaimRef,
    HardCoreAxiom,
    LiteratureSource,
    OpenConflict,
    ParameterCluster,
    ResearchIssue,
    VariableNode,
)
from rsi.llm.gateway import LLMGateway
from rsi.m0.prompts import M0_BOOTSTRAPPER_SYSTEM_PROMPT
from rsi.m0.schemas import BootstrapPlan, IntentDecomposition
from rsi.types import (
    CallerContext,
    HardCoreStatus,
    IssueKind,
    PAGEndpoint,
    PremiseType,
    VariableRole,
    VerificationStatus,
)


def _normalize_factor_key(text: str) -> str:
    return re.sub(r"[\s_\-()（）]+", "", text.lower())


def detect_literature_conflicts(
    sources: List[LiteratureSource],
    spread_threshold: float = 0.15,
) -> List[OpenConflict]:
    """Deterministically detect quantitative conflicts (spread >= 15%) across T3 literature claims."""
    buckets: Dict[str, List[Tuple[float, str, str, str, Dict[str, str]]]] = defaultdict(list)
    display_names: Dict[str, str] = {}

    for src in sources:
        for trp in src.triples:
            if trp.quantitative_value is None:
                continue
            if trp.quantitative_unit not in (None, "", "proportion", "ratio", "%", "percent"):
                continue
            val = float(trp.quantitative_value)
            if 1.0 < val <= 100.0:
                val = val / 100.0
            if not (0.0 <= val <= 1.0):
                continue
            key = _normalize_factor_key(trp.subject)
            if not key:
                continue
            display_names.setdefault(key, trp.subject)
            buckets[key].append((val, src.source_id, trp.triple_id, trp.quote or src.title, trp.boundary_tags))

    conflicts: List[OpenConflict] = []
    for key, entries in buckets.items():
        if len(entries) < 2:
            continue
        vals = [e[0] for e in entries]
        lo, hi = min(vals), max(vals)
        spread = hi - lo
        if spread >= spread_threshold:
            src_ids = sorted({e[1] for e in entries})
            claim_refs = [ClaimRef(paper_id=e[1], claim_id=e[2], quote=e[3][:180]) for e in entries[:6]]
            tag_values: Dict[str, set[str]] = defaultdict(set)
            for _, _, _, _, btags in entries:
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
                        f"不同文献对“{label}”的效应/占比估计存在显著分歧："
                        f"{lo * 100:.1f}% 至 {hi * 100:.1f}%（极差 {spread * 100:.1f}%）。"
                    ),
                    min_estimate=round(lo, 4),
                    max_estimate=round(hi, 4),
                    spread=round(spread, 4),
                    source_ids=src_ids,
                    claim_refs=claim_refs,
                    suspected_moderators=suspected_mods,
                )
            )
    return conflicts


class KBBootstrapper:
    """M0-3: Bottom-up KB bootstrapping (T3 PaperCards -> T1 Multi-Hop PAG -> T0 Charter -> T2 Issues)."""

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
        claims_by_id = {
            trp.triple_id: (s.source_id, trp)
            for s in sources
            if s.source_id in usable_sources
            for trp in s.triples
        }
        claims_by_source = {
            s.source_id: s.triples
            for s in sources
            if s.source_id in usable_sources
        }

        evidence_brief = "\n".join(
            f"- [{s.source_id}] ({s.pub_year}, {s.source_tier.value}/{s.reading_depth.value}, ESS={s.ess_single:.2f}) "
            f"{s.title}: {s.abstract_summary[:180]} | claims="
            + "; ".join(
                f"[{t.triple_id}] ({t.subject} {t.predicate} {t.obj}"
                + (f", val={t.quantitative_value}" if t.quantitative_value is not None else "")
                + (f", loc={t.evidence_loc}" if t.evidence_loc else "")
                + (f", tags={t.boundary_tags}" if t.boundary_tags else "")
                + ")"
                for t in s.triples[:5]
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
                "请严格按自底向上顺序组织：先基于 T3 论文证据卡对齐概念、构建多跳 PAG 机制图（节点尽量使用 design/mechanism/regime/metric 角色并关联 supporting_claim_ids 与 supporting_source_ids），"
                "再提炼统一术语符号词典 glossary、5-10 条简洁核心研究公理 axioms（无需强凑公式）与评测锚点 eval_anchor。\n"
                f"本研究是否估计因素占比：{intent.estimates_proportions()}。\n"
                f"T3 清洗浓缩后文献证据卡：\n{evidence_brief or '（暂无外部文献）'}"
            ),
            schema_cls=BootstrapPlan,
            call_tag="m0_bootstrap",
        )

        def _resolve_claim_refs(source_ids: List[str], claim_ids: List[str]) -> Tuple[List[str], List[ClaimRef]]:
            valid_sids = list(dict.fromkeys(sid for sid in source_ids if sid in usable_sources))
            refs: List[ClaimRef] = []
            seen: set[tuple[str, str]] = set()
            for cid in claim_ids:
                if cid in claims_by_id:
                    sid, trp = claims_by_id[cid]
                    if sid not in valid_sids:
                        valid_sids.append(sid)
                    if (sid, cid) not in seen:
                        seen.add((sid, cid))
                        refs.append(
                            ClaimRef(
                                paper_id=sid,
                                claim_id=cid,
                                quote=trp.quote or trp.statement[:160],
                                evidence_loc=trp.evidence_loc,
                            )
                        )
            # If only paper-level source_ids were supplied, link their top claim so lineage is never blank
            if not refs:
                for sid in valid_sids[:3]:
                    trps = claims_by_source.get(sid, [])
                    if trps:
                        t0 = trps[0]
                        refs.append(
                            ClaimRef(
                                paper_id=sid,
                                claim_id=t0.triple_id,
                                quote=t0.quote or t0.statement[:160],
                                evidence_loc=t0.evidence_loc,
                            )
                        )
            return valid_sids, refs

        # ---- 1. Bottom-Up Step A: Populate T1 Multi-Hop PAG Skeleton (uncertain endpoints + u >= 0.50) ----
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
                    reason="M0-3 bootstrap outcome/metric node",
                ),
            )

        ess_init_cap = compute_m0_init_ess_cap(u_min=self.m0_u_min, W=2.0)
        proportion_factors: List[str] = []
        proportion_alphas: List[float] = []
        created_node_ids = {plan.outcome_node_id, *existing_state.nodes.keys()}

        for f in plan.factors:
            valid_sids, claim_refs = _resolve_claim_refs(f.supporting_source_ids, f.supporting_claim_ids)
            node = VariableNode(
                node_id=f.node_id,
                name=f.name,
                symbol=f.symbol,
                role=f.role,
                description=f.description,
                aliases=f.aliases,
                unit=f.unit,
                value_range=f.value_range,
                origin="M0_LIT_SKELETON",
                provenance_refs=claim_refs,
            )
            if f.node_id not in created_node_ids:
                kb.t1.apply_operation(
                    ctx,
                    ACEOperation(
                        op_type=ACEOperationType.ADD_NODE,
                        payload=node.model_dump(mode="json"),
                        reason="M0-3 bootstrap aligned concept node",
                    ),
                )
                created_node_ids.add(f.node_id)

            if not plan.proposed_edges:
                endpoint = (
                    f.suspected_endpoint
                    if f.suspected_endpoint in M0_ALLOWED_PAG_ENDPOINTS
                    else PAGEndpoint.PARTIAL_UV
                )
                init_ess = min(ess_init_cap, kb.t3.compute_capped_ess(ctx, valid_sids))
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
                    supporting_source_ids=valid_sids,
                    claim_refs=claim_refs,
                )
                kb.t1.apply_operation(
                    ctx,
                    ACEOperation(
                        op_type=ACEOperationType.UPSERT_EDGE_SKELETON,
                        payload=edge.model_dump(mode="json"),
                        reason="M0-3 bootstrap skeleton edge with capped literature ESS",
                    ),
                )

            if f.role in (VariableRole.OBSERVABLE, VariableRole.CONTROLLABLE, VariableRole.DESIGN):
                proportion_factors.append(f.node_id)
                guess = f.prior_proportion_guess if f.prior_proportion_guess is not None else 0.15
                proportion_alphas.append(max(0.25, guess * 4.0))

        # Apply explicit multi-hop proposed_edges when provided (V3 CS primary path!)
        for ep in plan.proposed_edges:
            if ep.source_id not in created_node_ids or ep.target_id not in created_node_ids or ep.source_id == ep.target_id:
                continue
            valid_sids, claim_refs = _resolve_claim_refs(ep.supporting_source_ids, ep.supporting_claim_ids)
            endpoint = (
                ep.suspected_endpoint
                if ep.suspected_endpoint in M0_ALLOWED_PAG_ENDPOINTS
                else PAGEndpoint.PARTIAL_UV
            )
            init_ess = min(ess_init_cap, kb.t3.compute_capped_ess(ctx, valid_sids))
            r_lit = init_ess * ep.prior_support_ratio
            s_lit = init_ess * (1.0 - ep.prior_support_ratio)
            edge = CausalEdgeRecord(
                edge_id=f"e_{ep.source_id}_to_{ep.target_id}",
                source_id=ep.source_id,
                target_id=ep.target_id,
                origin="M0_LIT_SKELETON",
                relation_kind=ep.relation_kind,
                effect_sign=ep.effect_sign,
                effect_summary=ep.effect_summary,
                condition_context=ep.condition_context or "global",
                alpha_lit=round(1.0 + r_lit, 4),
                beta_lit=round(1.0 + s_lit, 4),
                w_vague=self.default_w_vague,
                pag_endpoint=endpoint,
                opinion_b=r_lit / (2.0 + init_ess),
                opinion_d=s_lit / (2.0 + init_ess),
                opinion_u=2.0 / (2.0 + init_ess),
                supporting_source_ids=valid_sids,
                claim_refs=claim_refs,
            )
            kb.t1.apply_operation(
                ctx,
                ACEOperation(
                    op_type=ACEOperationType.UPSERT_EDGE_SKELETON,
                    payload=edge.model_dump(mode="json"),
                    reason="M0-3 bootstrap multi-hop PAG edge with claim-level provenance",
                ),
            )

        # Register proportion parameter cluster ONLY when study explicitly estimates factor shares (legacy Track B)
        estimates_proportions = intent.estimates_proportions()
        if len(proportion_factors) >= 2 and estimates_proportions:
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
                sim_counts=[0.0] * len(proportion_factors),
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

        # ---- 2. Bottom-Up Step B: Populate T0 Starting Premises, Unified Glossary & EvalAnchor ----
        kb.t0.set_scope(
            ctx,
            plan.scope.model_copy(update={"status": HardCoreStatus.DRAFT_PENDING_HUMAN, "calibrated_choices": {}}),
        )
        for term in plan.glossary:
            kb.t0.upsert_glossary_term(ctx, term)
        axioms = list(plan.axioms)
        if estimates_proportions and not any("sum" in a.expression.lower() or "单纯形" in a.name for a in axioms):
            axioms.append(
                HardCoreAxiom(
                    name="占比单纯形守恒约束",
                    expression="sum_k w_k = 1, w_k >= 0",
                    description="各影响因素归因占比之和恒等于 1 且非负",
                    premise_type=PremiseType.THEORY_BOUND,
                    status=HardCoreStatus.DRAFT_PENDING_HUMAN,
                )
            )
        for ax in axioms:
            kb.t0.upsert_axiom(ctx, ax.model_copy(update={"status": HardCoreStatus.DRAFT_PENDING_HUMAN}))
        for opd in plan.operational_definitions:
            kb.t0.upsert_definition(
                ctx, opd.model_copy(update={"status": HardCoreStatus.DRAFT_PENDING_HUMAN})
            )
        if plan.eval_anchor is not None:
            kb.t0.set_eval_anchor(ctx, plan.eval_anchor)

        # ---- 3. Bottom-Up Step C: Populate T2 Unified ResearchIssues + Legacy Conflicts/Routes ----
        conflicts = detect_literature_conflicts(sources, spread_threshold=0.15)
        t1_now = kb.t1.replay(ctx)
        for conf in conflicts:
            kb.t2.add_open_conflict(ctx, conf)
            matched_edges = [
                e.edge_id
                for e in t1_now.active_edges()
                if conf.factor_or_edge.lower() in (t1_now.nodes.get(e.source_id).name.lower() if e.source_id in t1_now.nodes else "")
            ]
            kb.t2.upsert_issue(
                ctx,
                ResearchIssue(
                    issue_id=f"iss_{conf.conflict_id}",
                    kind=IssueKind.CONFLICT,
                    title=f"文献分歧：{conf.factor_or_edge}",
                    summary=conf.summary,
                    target_edge_ids=matched_edges,
                    claim_refs=conf.claim_refs,
                    suspected_moderators=conf.suspected_moderators,
                ),
            )

        # Also seed high-uncertainty blind-spot issues directly from the newly built PAG
        top_uncertain = sorted(t1_now.active_edges(), key=lambda e: (e.conflict_score, e.opinion_u), reverse=True)[:3]
        for edge in top_uncertain:
            sn = t1_now.nodes[edge.source_id].name if edge.source_id in t1_now.nodes else edge.source_id
            tn = t1_now.nodes[edge.target_id].name if edge.target_id in t1_now.nodes else edge.target_id
            kb.t2.upsert_issue(
                ctx,
                ResearchIssue(
                    issue_id=f"iss_pag_{edge.edge_id[:20]}",
                    kind=IssueKind.BLIND_SPOT,
                    title=f"待实证机制：{sn} {edge.pag_endpoint.value} {tn}",
                    summary=f"冷启动文献阶段无知度 u={edge.opinion_u:.2f}、冲突度 c={edge.conflict_score:.2f}，需受控实验确证方向与效应量。",
                    target_node_ids=[edge.source_id, edge.target_id],
                    target_edge_ids=[edge.edge_id],
                    claim_refs=edge.claim_refs[:3],
                ),
            )

        for route in plan.modeling_routes:
            kb.t2.add_modeling_route_draft(
                ctx, route.model_copy(update={"preregistration_hash": None})
            )

        return plan
