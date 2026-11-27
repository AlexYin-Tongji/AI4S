"""Knowledge Context Projector (V3): Deterministic stage-tailored views from T0-T3 for downstream LLMs."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional, Sequence, Set

from pydantic import BaseModel, Field

from rsi.kb.models import CausalEdgeRecord, LiteratureSource, VariableNode
from rsi.kb.t0_hardcore import compile_charter_prompt_block
from rsi.types import CallerContext, IssueStatus, ModuleRole

ProjectionStage = Literal["M1_FRAME", "M2_PROPOSE", "M3_DESIGN", "M5_AUDIT", "M5_REFINE"]


class ProjectedContext(BaseModel):
    """Structured multi-view context bundle with explicit view inventory and character budget."""

    stage: ProjectionStage
    views_included: List[str] = Field(default_factory=list)
    sections: Dict[str, str] = Field(default_factory=dict)
    rendered_prompt: str = ""
    char_count: int = 0


def _truncate_budget(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 24)].rstrip() + "\n...(已按投影预算截断)"


class KnowledgeContextProjector:
    """Projects the 4-tier KB into 5 atomic high-SNR views tailored to each LLM's exact cognitive role."""

    def __init__(self, kb: "KnowledgeBase") -> None:  # type: ignore[name-defined]
        self.kb = kb

    # ------------------------------------------------------------
    # View 1: Always-On T0 Constitution Prefix (~600-1000 tokens)
    # ------------------------------------------------------------
    def view_v1_t0_charter(self, ctx: CallerContext, max_chars: int = 3200) -> str:
        charter = self.kb.t0.get_charter(ctx)
        if charter is not None and charter.compiled_prompt_block:
            return _truncate_budget(charter.compiled_prompt_block, max_chars)
        scope = self.kb.t0.get_scope(ctx)
        if scope is None:
            return "## T0 研究宪法\n（尚未初始化研究边界与公理）"
        block = compile_charter_prompt_block(
            query_raw=charter.query_raw if charter else self.kb.project_id,
            scope=scope,
            glossary=self.kb.t0.list_glossary(ctx),
            axioms=self.kb.t0.list_axioms(ctx),
            definitions=self.kb.t0.list_definitions(ctx),
            eval_anchor=self.kb.t0.get_eval_anchor(ctx),
            version=charter.version if charter else 0,
        )
        return _truncate_budget(block, max_chars)

    # ------------------------------------------------------------
    # View 2: T1 Global PAG Topology Skeleton (Compressed)
    # ------------------------------------------------------------
    def view_v2_t1_global(
        self,
        ctx: CallerContext,
        max_edges: int = 24,
        max_chars: int = 3800,
    ) -> str:
        t1 = self.kb.t1.replay(ctx)
        nodes = t1.active_nodes()
        edges = sorted(
            t1.active_edges(),
            key=lambda e: (e.conflict_score, e.opinion_u, e.edge_id),
            reverse=True,
        )
        nmap = {n.node_id: n for n in nodes}
        lines = [f"## T1 全局机制因果图骨架（{len(nodes)} 节点 · {len(edges)} 边）"]
        if nodes:
            node_bits = [
                f"{n.name}{f'[{n.symbol}]' if n.symbol else ''}({n.node_id}:{n.role.value})"
                for n in nodes[:25]
            ]
            lines.append("- **节点**：" + "；".join(node_bits))
        if edges:
            lines.append("- **核心边（按冲突度与无知度排序）**：")
            for e in edges[:max_edges]:
                sn = nmap[e.source_id].name if e.source_id in nmap else e.source_id
                tn = nmap[e.target_id].name if e.target_id in nmap else e.target_id
                reg = f" @{e.condition_context}" if e.condition_context != "global" else ""
                split_flag = " [建议条件分裂]" if e.recommend_regime_split else ""
                lines.append(
                    f"  - `{e.edge_id}`: {sn} {e.pag_endpoint.value} {tn} "
                    f"[{e.relation_kind.value}/{e.effect_sign.value}{reg}] "
                    f"(b={e.opinion_b:.2f}, d={e.opinion_d:.2f}, u={e.opinion_u:.2f}, c={e.conflict_score:.2f}, "
                    f"scope={e.evidence_scope.value}){split_flag}"
                )
        return _truncate_budget("\n".join(lines), max_chars)

    # ------------------------------------------------------------
    # View 3: T1 Local Ego-Subgraph + Spatial Provenance Details
    # ------------------------------------------------------------
    def view_v3_t1_local_spatial(
        self,
        ctx: CallerContext,
        focus_node_ids: Sequence[str] = (),
        focus_edge_ids: Sequence[str] = (),
        hops: int = 1,
        include_literature_claims: bool = True,
        max_chars: int = 5200,
    ) -> str:
        t1 = self.kb.t1.replay(ctx)
        active_nodes: Dict[str, VariableNode] = {n.node_id: n for n in t1.active_nodes()}
        active_edges: Dict[str, CausalEdgeRecord] = {e.edge_id: e for e in t1.active_edges()}

        seed_nodes: Set[str] = {nid for nid in focus_node_ids if nid in active_nodes}
        for eid in focus_edge_ids:
            if eid in active_edges:
                seed_nodes.add(active_edges[eid].source_id)
                seed_nodes.add(active_edges[eid].target_id)
        if not seed_nodes:
            seed_nodes = set(list(active_nodes.keys())[:8])

        # Expand k-hop neighborhood (Markov blanket / confounders / regime moderators)
        frontier = set(seed_nodes)
        scoped_nodes = set(seed_nodes)
        for _ in range(max(0, hops)):
            nxt: Set[str] = set()
            for e in active_edges.values():
                if e.source_id in frontier or e.target_id in frontier:
                    nxt.add(e.source_id)
                    nxt.add(e.target_id)
            scoped_nodes |= nxt
            frontier = nxt

        scoped_edges = [
            e for e in active_edges.values()
            if e.source_id in scoped_nodes and e.target_id in scoped_nodes
        ]
        sources_map: Dict[str, LiteratureSource] = {}
        if include_literature_claims:
            anchor_ctx = CallerContext(role=ModuleRole.ANCHOR)
            sources_map = {s.source_id: s for s in self.kb.t3.list_sources(anchor_ctx, include_banned=False)}

        lines = [f"## T1 局部子图与空间溯源视图（{len(scoped_nodes)} 节点 · {len(scoped_edges)} 边）"]
        for nid in sorted(scoped_nodes):
            n = active_nodes.get(nid)
            if not n:
                continue
            sym = f" [{n.symbol}]" if n.symbol else ""
            alias_s = f" 别名={','.join(n.aliases[:4])}" if n.aliases else ""
            lines.append(f"- 节点 `{n.node_id}` **{n.name}**{sym} ({n.role.value}){alias_s}: {n.description}")

        for e in scoped_edges:
            sn = active_nodes[e.source_id].name if e.source_id in active_nodes else e.source_id
            tn = active_nodes[e.target_id].name if e.target_id in active_nodes else e.target_id
            lines.append(
                f"- 边 `{e.edge_id}`: {sn} {e.pag_endpoint.value} {tn} "
                f"(条件={e.condition_context}, b={e.opinion_b:.2f}, d={e.opinion_d:.2f}, u={e.opinion_u:.2f}, "
                f"c={e.conflict_score:.2f}, w_lit={e.w_lit_post:.2f}, scope={e.evidence_scope.value})"
            )
            if e.effect_summary:
                lines.append(f"  - 效应摘要：{e.effect_summary}")
            if e.experiment_refs:
                for ref in e.experiment_refs[-2:]:
                    lines.append(
                        f"  - [本系统实证 {ref.telemetry_id}/{ref.evidence_scope.value}] {ref.effect_summary}"
                    )
            if include_literature_claims:
                if e.claim_refs:
                    for cref in e.claim_refs[:3]:
                        src = sources_map.get(cref.paper_id)
                        ptitle = f"{src.title[:48]} ({src.pub_year})" if src else cref.paper_id
                        loc = f" @{cref.evidence_loc}" if cref.evidence_loc else ""
                        lines.append(f"  - [文献依据 {ptitle}{loc}] {cref.quote[:160]}")
                elif e.supporting_source_ids:
                    cited = [
                        f"{sources_map[sid].title[:42]}({sources_map[sid].pub_year})"
                        for sid in e.supporting_source_ids[:3]
                        if sid in sources_map
                    ]
                    if cited:
                        lines.append("  - [支撑文献] " + "；".join(cited))

        return _truncate_budget("\n".join(lines), max_chars)

    # ------------------------------------------------------------
    # View 4: Temporal Evolution Delta View (Recent Changes)
    # ------------------------------------------------------------
    def view_v4_temporal_delta(
        self,
        ctx: CallerContext,
        lookback_events: int = 12,
        max_chars: int = 2400,
    ) -> str:
        t1_events = self.kb.ledger.list_events(stream="T1_ACE")
        if not t1_events:
            return "## 时间演化差分\n（尚无图谱演化历史）"

        latest_seq = t1_events[-1].seq
        snaps = self.kb.ledger.list_snapshots()
        baseline_seq = snaps[0].head_event_seq if snaps else max(0, t1_events[max(0, len(t1_events) - lookback_events)].seq - 1)
        diff = self.kb.t1.diff(ctx, from_seq=baseline_seq, to_seq=latest_seq)

        lines = [f"## 时间演化差分（事件 #{diff.from_seq} → #{diff.to_seq}）"]
        if diff.added_nodes:
            lines.append(f"- 新增节点：{', '.join(diff.added_nodes[:8])}")
        if diff.endpoint_transitions:
            trans = [f"{t['edge_id']} ({t['from']} → {t['to']})" for t in diff.endpoint_transitions[:6]]
            lines.append("- PAG 端点跃迁：" + "；".join(trans))
        if diff.regime_splits:
            splits = [f"{s['parent_edge_id']} → {s['conditions']}" for s in diff.regime_splits[:4]]
            lines.append("- 条件分裂：" + "；".join(splits))
        if diff.discounted_literature_edges:
            disc = [f"{d['edge_id']} (BF={d['bf_conflict']:.1f}, w_lit→{d['w_lit_after']:.2f})" for d in diff.discounted_literature_edges[:4]]
            lines.append("- 被实证自动卸载的冲突文献边：" + "；".join(disc))
        if diff.uncertainty_deltas:
            top_du = sorted(diff.uncertainty_deltas, key=lambda x: abs(x["delta_u"]), reverse=True)[:5]
            lines.append(
                "- 无知度显著变化："
                + "；".join(f"{x['edge_id']}: {x['u_before']:.2f}→{x['u_after']:.2f}" for x in top_du)
            )

        # Include recent T2 hypothesis outcomes for reflection
        cards = self.kb.t2.list_hypothesis_cards(ctx)
        if cards:
            lines.append("- 近期假说演化：")
            for c in cards[-4:]:
                lines.append(f"  - [{c.status.value}] {c.hypothesis_id} ({c.title}): {c.proposed_pag_patch.patch_type}")
        if len(lines) == 1:
            lines.append("- 较基线暂无结构或后验变动。")
        return _truncate_budget("\n".join(lines), max_chars)

    # ------------------------------------------------------------
    # View 5: On-Demand Sparse T3 Literature View (Top 3-5 Claims)
    # ------------------------------------------------------------
    def view_v5_t3_sparse(
        self,
        ctx: CallerContext,
        query: str,
        top_k: int = 4,
        max_chars: int = 3200,
    ) -> str:
        if not query.strip():
            return ""
        recall_ctx = ctx if ctx.role in (ModuleRole.M0, ModuleRole.M1, ModuleRole.ANCHOR) else CallerContext(role=ModuleRole.M1)
        hits = self.kb.t3.sparse_recall(recall_ctx, query=query, top_k=min(5, max(1, top_k)))
        if not hits:
            return "## T3 稀疏文献线索\n（无匹配文献）"
        lines = [f"## T3 按需稀疏文献线索（Top {len(hits)}）"]
        for h in hits:
            s = h.source
            lines.append(
                f"- [{s.source_id}] ({s.pub_year}, {s.source_tier.value}/{s.reading_depth.value}, ESS={s.ess_single:.2f}) **{s.title}**"
            )
            if s.limitations:
                lines.append(f"  - 论文局限：{'；'.join(s.limitations[:2])}")
            for trp in h.matched_triples[:2]:
                loc = f" @{trp.evidence_loc}" if trp.evidence_loc else ""
                stmt = trp.statement or f"{trp.subject} {trp.predicate} {trp.obj}"
                quant = f" [{trp.quantitative_summary}]" if trp.quantitative_summary else ""
                lines.append(f"  - Claim `{trp.triple_id}`{loc}: {stmt}{quant}")
        return _truncate_budget("\n".join(lines), max_chars)

    # ------------------------------------------------------------
    # Stage x View Projection Matrix (Enforces Anti-Pollution Isolation)
    # ------------------------------------------------------------
    def project_for_stage(
        self,
        ctx: CallerContext,
        stage: ProjectionStage,
        *,
        focus_node_ids: Sequence[str] = (),
        focus_edge_ids: Sequence[str] = (),
        sparse_query: str = "",
        sparse_top_k: int = 4,
    ) -> ProjectedContext:
        sections: Dict[str, str] = {}
        views: List[str] = []

        if stage == "M1_FRAME":
            sections["V1_T0_CHARTER"] = self.view_v1_t0_charter(ctx)
            sections["V2_T1_GLOBAL"] = self.view_v2_t1_global(ctx)
            sections["V4_TEMPORAL_DELTA"] = self.view_v4_temporal_delta(ctx)
            issues = self.kb.t2.list_issues(ctx, status=IssueStatus.OPEN)
            if issues:
                sections["T2_OPEN_ISSUES"] = "## T2 活跃研究议题\n" + "\n".join(
                    f"- [{i.kind.value}] `{i.issue_id}` {i.title}: {i.summary}" for i in issues[:8]
                )
            if sparse_query:
                sections["V5_T3_SPARSE"] = self.view_v5_t3_sparse(ctx, sparse_query, top_k=sparse_top_k)

        elif stage == "M2_PROPOSE":
            sections["V1_T0_CHARTER"] = self.view_v1_t0_charter(ctx)
            sections["V3_T1_LOCAL_SPATIAL"] = self.view_v3_t1_local_spatial(
                ctx, focus_node_ids=focus_node_ids, focus_edge_ids=focus_edge_ids, hops=1, include_literature_claims=True
            )
            sections["V4_TEMPORAL_DELTA"] = self.view_v4_temporal_delta(ctx, lookback_events=8)
            if sparse_query:
                sections["V5_T3_SPARSE"] = self.view_v5_t3_sparse(ctx, sparse_query, top_k=min(3, sparse_top_k))

        elif stage == "M3_DESIGN":
            # Deliberately omits T3 literature opinions to prevent cherry-picked experimental designs!
            sections["V1_T0_CHARTER"] = self.view_v1_t0_charter(ctx)
            sections["V3_T1_LOCAL_CONFOUNDERS"] = self.view_v3_t1_local_spatial(
                ctx, focus_node_ids=focus_node_ids, focus_edge_ids=focus_edge_ids, hops=1, include_literature_claims=False
            )

        elif stage == "M5_AUDIT":
            # Strict clean-context blind audit: ONLY T0 eval rules, zero T1/T3/history bias!
            charter = self.kb.t0.get_charter(ctx)
            eval_lines = ["## T0 评测底线"]
            if charter and charter.eval_anchor:
                eval_lines.append(f"- 主指标：{charter.eval_anchor.primary_metric}")
                if charter.eval_anchor.guardrail_metrics:
                    eval_lines.append(f"- 护栏指标：{', '.join(charter.eval_anchor.guardrail_metrics)}")
            elif charter:
                eval_lines.append(f"- 研究目标：{charter.query_raw}")
            sections["V1_T0_EVAL_ONLY"] = "\n".join(eval_lines)

        elif stage == "M5_REFINE":
            sections["V1_T0_CHARTER"] = self.view_v1_t0_charter(ctx)
            sections["V3_T1_LOCAL_SPATIAL"] = self.view_v3_t1_local_spatial(
                ctx, focus_node_ids=focus_node_ids, focus_edge_ids=focus_edge_ids, hops=1, include_literature_claims=True
            )
            sections["V4_TEMPORAL_DELTA"] = self.view_v4_temporal_delta(ctx)

        views = list(sections.keys())
        rendered = "\n\n".join(v for v in sections.values() if v.strip())
        return ProjectedContext(
            stage=stage,
            views_included=views,
            sections=sections,
            rendered_prompt=rendered,
            char_count=len(rendered),
        )
