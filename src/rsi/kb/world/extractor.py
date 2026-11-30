"""L2 4-Stage Cross-Disciplinary World Graph Extractor (Harvest -> Canonicalize -> Tiered BFS -> Math Gate)."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

from rsi.anchor.camel_guard import M0_ALLOWED_PAG_ENDPOINTS
from rsi.anchor.math_engine import compute_m0_init_ess_cap, evaluate_pag_edge_math
from rsi.kb.info.facade import InformationLayerFacade
from rsi.kb.info.models import AtomicClaim
from rsi.kb.models import ClaimRef
from rsi.kb.world.math_engine import (
    bayesian_continuous_meta_update,
    propagate_meek_rules,
    rank_interventions_by_eig,
)
from rsi.kb.world.models import (
    BFSNeighborhoodExpansion,
    CanonicalVariableBatch,
    VariableCategory,
    WorldBuildReport,
    WorldCausalEdge,
    WorldGraphState,
    WorldVariable,
)
from rsi.llm.gateway import LLMGateway
from rsi.types import CallerContext, PAGEndpoint, RelationKind

_CANONICALIZE_SYSTEM = """你是跨学科因果世界模型（L2）的变量归一化专家（Stage 2 · Canonical Variable Resolution）。
你会收到从 L4 信息层所有原子论断中汇总出的原始概念提及与论断摘要。请完成变量抽取与归一化：
1. 合并跨论文同义词（如不同论文对同一物理量/指标/机制的不同命名），放入同一个规范变量节点的 aliases；
2. 剔除空泛、不可操作化的宏大词（如“系统整体性能”“社会综合影响”），写入 discarded_vague_mentions；
3. 为每个规范变量分配严格的跨学科因果角色 category：
   - INTERVENTION_DESIGN（可控干预/实验处理/设计变量）
   - MECHANISM_STATE（中间传导机理/物理、生物或算法内部状态）
   - REGIME_CONTEXT（环境边界/调节条件，如温度、pH、人群、硬件规模）
   - OUTCOME_METRIC（核心目标可测指标）
   - CONFOUNDER_LATENT（疑似未观测混杂变量）
4. 明确标注 observability（OBSERVABLE / LATENT / DERIVED）、unit、aliases 和 supporting_claim_ids。
节点 ID 使用简短英文 snake_case（如 nanoplastic_size, ros_stress, fv_fm_ratio）。"""

_BFS_NEIGHBOR_SYSTEM = """你是跨学科因果世界模型（L2）的局部邻域建边专家（Stage 3 · Tiered BFS Causal Expansion）。
为了避免一次性画全图导致的幻觉边和非法环，现在每次只聚焦**一个源节点（source_id）**，基于 L4 召回的相关论断与原文分块，判断它直接因果影响或调节哪些**已注册候选目标节点**：
1. 严禁连接违反因果层级约束的非法逆向边（如 OUTCOME_METRIC 不能反向因果指向 INTERVENTION_DESIGN）；
2. 若源节点是 REGIME_CONTEXT，优先使用 relation_kind="MODERATES"；
3. 若文献只表明相关或存在潜在混杂，suspected_endpoint 必须保持保守（o-> 或 o-o），冷启动阶段绝不声称已完全确证的 ->；
4. 每条边必须附上真实的 supporting_claim_ids 与简洁的 effect_summary / condition_context。"""


class FourStageWorldExtractor:
    """Constructs a cross-disciplinary L2 Causal World Model bottom-up from L4 Information Layer."""

    def __init__(self, llm: LLMGateway, u_min_cold_start: float = 0.50, w_vague: float = 0.30) -> None:
        self.llm = llm
        self.u_min_cold_start = u_min_cold_start
        self.w_vague = w_vague

    @staticmethod
    def _harvest_claim_mentions(claims: Sequence[AtomicClaim]) -> str:
        """Stage 1: Aggregate raw entity mentions, quantitative specs & regime tags from L4 claims."""
        entity_claims: Dict[str, List[str]] = defaultdict(list)
        for c in claims:
            ents = list(c.extracted_entities) or [c.subject, c.obj]
            for e in ents:
                key = e.strip()
                if key:
                    entity_claims[key].append(c.claim_id)
        lines: List[str] = ["### 原始概念提及频次"]
        for ent, cids in sorted(entity_claims.items(), key=lambda kv: len(kv[1]), reverse=True)[:40]:
            lines.append(f"- {ent} (claims={len(cids)}: {', '.join(cids[:4])})")
        lines.append("\n### L4 原子论断列表")
        for c in claims[:50]:
            q_txt = f" | val={c.quantitative_value} {c.quantitative_unit or ''}" if c.quantitative_value is not None else ""
            reg_txt = f" | regime={c.regime_conditions}" if c.regime_conditions else ""
            lines.append(
                f"- [{c.claim_id}] ({c.claim_type.value}, dir={c.effect_direction.value}) "
                f"{c.subject} --[{c.predicate}]--> {c.obj} : {c.statement[:180]}{q_txt}{reg_txt}"
            )
        return "\n".join(lines)

    async def extract_world_graph(
        self,
        ctx: CallerContext,
        info: InformationLayerFacade,
        research_topic: str,
        max_bfs_nodes: int = 12,
    ) -> WorldBuildReport:
        """Execute 4-stage pipeline: Harvest -> Canonicalize -> Tiered BFS -> Math & Meek Gate."""
        claims = info.list_claims(ctx)
        sources = info.list_sources(ctx)
        landscape = info.get_landscape(ctx)
        claims_by_id = {c.claim_id: c for c in claims}

        # Stage 1: Harvest
        harvest_text = self._harvest_claim_mentions(claims)
        landscape_summary = landscape.root.summary if landscape.root else "（暂无主题树摘要）"

        # Stage 2: Canonical Variable Resolution & Granularity Control
        canon_batch = await self.llm.privileged.complete_structured(
            system_prompt=_CANONICALIZE_SYSTEM,
            user_prompt=(
                f"研究课题：{research_topic}\n"
                f"L4 全局文献景观：{landscape_summary}\n\n"
                f"{harvest_text}\n\n"
                "请归一化并输出高质量的因果世界模型规范变量节点列表。"
            ),
            schema_cls=CanonicalVariableBatch,
            call_tag="l2_canonicalize_variables",
        )

        variables: Dict[str, WorldVariable] = {}
        for vp in canon_batch.variables:
            refs = [
                ClaimRef(
                    paper_id=claims_by_id[cid].source_id,
                    claim_id=cid,
                    quote=claims_by_id[cid].verbatim_quote or claims_by_id[cid].statement[:160],
                    evidence_loc=claims_by_id[cid].evidence_loc or claims_by_id[cid].chunk_id,
                )
                for cid in vp.supporting_claim_ids
                if cid in claims_by_id
            ]
            variables[vp.node_id] = WorldVariable(
                node_id=vp.node_id,
                name=vp.name,
                symbol=vp.symbol,
                category=vp.category,
                observability=vp.observability,
                description=vp.description,
                unit=vp.unit,
                value_range=vp.value_range,
                aliases=vp.aliases,
                claim_refs=refs,
            )

        # Stage 3: Topological Tiering + BFS Local Neighborhood Expansion
        ordered_sources = sorted(
            [v for v in variables.values() if v.category != VariableCategory.OUTCOME_METRIC],
            key=lambda v: (v.category.causal_tier, v.node_id),
        )[:max_bfs_nodes]

        edges: Dict[str, WorldCausalEdge] = {}
        ess_cap = compute_m0_init_ess_cap(u_min=self.u_min_cold_start, W=2.0)

        for src_var in ordered_sources:
            # Allowed downstream targets respect coarse topological tier
            allowed_targets = [
                v
                for v in variables.values()
                if v.node_id != src_var.node_id
                and (
                    src_var.category == VariableCategory.REGIME_CONTEXT
                    or v.category.causal_tier >= src_var.category.causal_tier
                )
            ]
            if not allowed_targets:
                continue

            # Retrieve focused L4 claims & chunks specifically about this source variable
            query_str = " ".join([src_var.name, *src_var.aliases[:3]])
            recalled_claims = await info.retrieve_claims(ctx, query=query_str, top_k=8)
            evidence_lines = "\n".join(
                f"- [{r.claim.claim_id}] ({r.claim.claim_type.value}, dir={r.claim.effect_direction.value}, "
                f"val={r.claim.quantitative_value}, regime={r.claim.regime_conditions}) "
                f"{r.claim.statement or f'{r.claim.subject} {r.claim.predicate} {r.claim.obj}'}"
                for r in recalled_claims
            ) or "（无直接匹配论断）"
            target_catalog = "\n".join(
                f"- {t.node_id} ({t.name} | {t.category.value} | aliases={t.aliases[:3]})"
                for t in allowed_targets
            )

            bfs_res = await self.llm.privileged.complete_structured(
                system_prompt=_BFS_NEIGHBOR_SYSTEM,
                user_prompt=(
                    f"研究课题：{research_topic}\n"
                    f"当前展开源节点：{src_var.node_id}（{src_var.name} | {src_var.category.value} | {src_var.description}）\n\n"
                    f"允许连接的候选目标节点：\n{target_catalog}\n\n"
                    f"L4 召回的相关原子论断：\n{evidence_lines}\n\n"
                    "请输出该源节点的直接因果或调节出边（outgoing_edges）。"
                ),
                schema_cls=BFSNeighborhoodExpansion,
                call_tag=f"l2_bfs_{src_var.node_id}",
            )

            for ep in bfs_res.outgoing_edges:
                if ep.target_id not in variables or ep.target_id == src_var.node_id:
                    continue
                tgt_var = variables[ep.target_id]
                # Enforce coarse causal tier rule for causal edges
                if (
                    ep.relation_kind == RelationKind.CAUSAL_EFFECT
                    and src_var.category.causal_tier > tgt_var.category.causal_tier
                ):
                    continue

                valid_cids = [cid for cid in ep.supporting_claim_ids if cid in claims_by_id]
                refs = [
                    ClaimRef(
                        paper_id=claims_by_id[cid].source_id,
                        claim_id=cid,
                        quote=claims_by_id[cid].verbatim_quote or claims_by_id[cid].statement[:160],
                        evidence_loc=claims_by_id[cid].evidence_loc or claims_by_id[cid].chunk_id,
                    )
                    for cid in valid_cids
                ]
                src_ids = sorted({r.paper_id for r in refs})
                init_ess = min(ess_cap, info.store.compute_capped_ess(ctx, src_ids)) if src_ids else 0.6
                r_lit = init_ess * ep.prior_support_ratio
                s_lit = init_ess * (1.0 - ep.prior_support_ratio)
                alpha_lit = round(1.0 + r_lit, 4)
                beta_lit = round(1.0 + s_lit, 4)
                safe_endpoint = (
                    ep.suspected_endpoint
                    if ep.suspected_endpoint in M0_ALLOWED_PAG_ENDPOINTS
                    else PAGEndpoint.PARTIAL_UV
                )
                verdict = evaluate_pag_edge_math(
                    alpha_lit=alpha_lit,
                    beta_lit=beta_lit,
                    emp_k=0.0,
                    emp_n=0.0,
                    w_vague=self.w_vague,
                    current_endpoint=safe_endpoint,
                    force_m0_skeleton=True,
                )

                # Compute continuous Bayesian meta-analysis summary if quantitative claims exist
                quant_obs: List[Tuple[float, float]] = []
                unit_label = "standardized"
                for cid in valid_cids:
                    clm = claims_by_id[cid]
                    if clm.quantitative_value is not None:
                        quant_obs.append((float(clm.quantitative_value), 0.15))
                        if clm.quantitative_unit:
                            unit_label = clm.quantitative_unit
                eff_summary_obj = (
                    bayesian_continuous_meta_update(
                        prior_mean=quant_obs[0][0],
                        prior_sd=max(0.25, abs(quant_obs[0][0]) * 0.5),
                        observations=quant_obs,
                        w_vague=self.w_vague,
                        unit=unit_label,
                    )
                    if quant_obs
                    else None
                )
                # Flag potential regime conflict if cross-study heterogeneity tau_sq is high
                high_het = eff_summary_obj is not None and eff_summary_obj.tau_sq >= 0.01

                edge_id = f"e_{src_var.node_id}_to_{tgt_var.node_id}"
                edges[edge_id] = WorldCausalEdge(
                    edge_id=edge_id,
                    source_id=src_var.node_id,
                    target_id=tgt_var.node_id,
                    relation_kind=ep.relation_kind,
                    effect_sign=ep.effect_sign,
                    functional_hint=ep.functional_hint,
                    effect_summary=ep.effect_summary,
                    condition_context=ep.condition_context or "global",
                    pag_endpoint=verdict["pag_endpoint"],
                    alpha_lit=alpha_lit,
                    beta_lit=beta_lit,
                    w_vague=self.w_vague,
                    opinion_b=verdict["opinion_b"],
                    opinion_d=verdict["opinion_d"],
                    opinion_u=verdict["opinion_u"],
                    opinion_a=verdict["opinion_a"],
                    conflict_score=max(float(verdict["conflict_score"]), 0.45 if high_het else 0.0),
                    bf_conflict=verdict["bf_conflict"],
                    w_lit_post=verdict["w_lit_post"],
                    recommend_regime_split=bool(verdict["recommend_regime_split"] or high_het),
                    evidence_scope=verdict["evidence_scope"],
                    effect_size=eff_summary_obj,
                    supporting_source_ids=src_ids,
                    claim_refs=refs,
                )

        # Stage 4: Symbolic Consistency, Meek Propagation & Graph BOED Ranking
        raw_state = WorldGraphState(variables=variables, edges=edges)
        propagated_state, meek_report = propagate_meek_rules(raw_state, enforce_tier_order=True)
        top_interventions = rank_interventions_by_eig(propagated_state, top_k=5)
        high_tension = [
            e.edge_id
            for e in sorted(
                propagated_state.active_edges(),
                key=lambda e: (e.recommend_regime_split, e.conflict_score, e.opinion_u),
                reverse=True,
            )[:6]
        ]

        return WorldBuildReport(
            variables_created=len(propagated_state.active_variables()),
            edges_created=len(propagated_state.active_edges()),
            meek_report=meek_report,
            top_interventions=top_interventions,
            high_tension_edge_ids=high_tension,
            state=propagated_state,
        )
