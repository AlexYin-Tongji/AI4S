"""Bidirectional Spatial Lineage Engine (V3): Instant provenance tracing across T3 <-> T1 <-> T2."""

from __future__ import annotations

from typing import Any, Dict, List

from pydantic import BaseModel, Field

from rsi.types import CallerContext, ModuleRole


class LineageNode(BaseModel):
    entity_type: str
    entity_id: str
    title: str
    detail: str = ""
    meta: Dict[str, Any] = Field(default_factory=dict)


class LineageGraphReport(BaseModel):
    """Complete upstream roots (papers/claims/runs) and downstream impacts for any KB entity."""

    entity_id: str
    entity_type: str
    title: str
    upstream: List[LineageNode] = Field(default_factory=list)
    downstream: List[LineageNode] = Field(default_factory=list)


def trace_entity_lineage(
    kb: "KnowledgeBase",  # type: ignore[name-defined]
    ctx: CallerContext,
    entity_id: str,
) -> LineageGraphReport:
    """Resolve bidirectional spatial lineage for any node, edge, hypothesis, issue, paper, or claim ID."""
    anchor_ctx = ctx if ctx.role == ModuleRole.ANCHOR else CallerContext(role=ModuleRole.ANCHOR)
    t1 = kb.t1.replay(anchor_ctx)
    sources = kb.t3.list_sources(anchor_ctx, include_banned=True)
    sources_map = {s.source_id: s for s in sources}
    claims_map = {
        trp.triple_id: (s, trp)
        for s in sources
        for trp in s.triples
    }
    issues = kb.t2.list_issues(anchor_ctx)
    cards = kb.t2.list_hypothesis_cards(anchor_ctx)
    hsets = kb.t2.list_hypothesis_sets(anchor_ctx)

    upstream: List[LineageNode] = []
    downstream: List[LineageNode] = []

    def _add_claim_upstream(paper_id: str, claim_id: str, quote: str = "", loc: str = "") -> None:
        pair = claims_map.get(claim_id)
        if pair:
            src, trp = pair
            upstream.append(
                LineageNode(
                    entity_type="claim",
                    entity_id=trp.triple_id,
                    title=f"{src.title[:60]} ({src.pub_year})",
                    detail=trp.statement or trp.quote or f"{trp.subject} {trp.predicate} {trp.obj}",
                    meta={
                        "paper_id": src.source_id,
                        "venue": src.venue,
                        "reading_depth": src.reading_depth.value,
                        "evidence_loc": trp.evidence_loc or loc,
                        "quote": trp.quote or quote,
                        "url": src.url,
                    },
                )
            )
        elif paper_id in sources_map:
            src = sources_map[paper_id]
            upstream.append(
                LineageNode(
                    entity_type="paper",
                    entity_id=src.source_id,
                    title=f"{src.title[:60]} ({src.pub_year})",
                    detail=quote or src.abstract_summary[:160],
                    meta={"venue": src.venue, "reading_depth": src.reading_depth.value, "url": src.url},
                )
            )

    # Case 1: T1 Edge
    if entity_id in t1.edges:
        edge = t1.edges[entity_id]
        sn = t1.nodes[edge.source_id].name if edge.source_id in t1.nodes else edge.source_id
        tn = t1.nodes[edge.target_id].name if edge.target_id in t1.nodes else edge.target_id
        seen_papers: set[str] = set()
        for cref in edge.claim_refs:
            _add_claim_upstream(cref.paper_id, cref.claim_id, cref.quote, cref.evidence_loc)
            seen_papers.add(cref.paper_id)
        for sid in edge.supporting_source_ids:
            if sid not in seen_papers and sid in sources_map:
                s = sources_map[sid]
                upstream.append(
                    LineageNode(
                        entity_type="paper",
                        entity_id=s.source_id,
                        title=f"{s.title[:60]} ({s.pub_year})",
                        detail=s.abstract_summary[:160],
                        meta={"venue": s.venue, "reading_depth": s.reading_depth.value, "url": s.url},
                    )
                )
        for eref in edge.experiment_refs:
            upstream.append(
                LineageNode(
                    entity_type="experiment",
                    entity_id=eref.telemetry_id,
                    title=f"实验遥测 {eref.telemetry_id} ({eref.evidence_scope.value})",
                    detail=eref.effect_summary,
                    meta={"hypothesis_id": eref.hypothesis_id, "audit_id": eref.audit_id},
                )
            )
        for iss in issues:
            if entity_id in iss.target_edge_ids:
                downstream.append(
                    LineageNode(
                        entity_type="issue",
                        entity_id=iss.issue_id,
                        title=iss.title,
                        detail=iss.summary,
                        meta={"kind": iss.kind.value, "status": iss.status.value},
                    )
                )
        for card in cards:
            if entity_id in card.grounded_in.pag_edge_ids or card.proposed_pag_patch.target_edge_id == entity_id:
                downstream.append(
                    LineageNode(
                        entity_type="hypothesis",
                        entity_id=card.hypothesis_id,
                        title=card.title,
                        detail=card.mechanism_statement[:160],
                        meta={"status": card.status.value, "patch_type": card.proposed_pag_patch.patch_type},
                    )
                )
        return LineageGraphReport(
            entity_id=entity_id,
            entity_type="edge",
            title=f"{sn} {edge.pag_endpoint.value} {tn}",
            upstream=upstream,
            downstream=downstream,
        )

    # Case 2: T1 Node
    if entity_id in t1.nodes:
        node = t1.nodes[entity_id]
        for cref in node.provenance_refs:
            _add_claim_upstream(cref.paper_id, cref.claim_id, cref.quote, cref.evidence_loc)
        for mid in node.merged_from:
            if mid in t1.nodes:
                upstream.append(
                    LineageNode(
                        entity_type="node",
                        entity_id=mid,
                        title=f"合并自旧概念：{t1.nodes[mid].name}",
                        detail=t1.nodes[mid].description,
                    )
                )
        for edge in t1.active_edges():
            if edge.source_id == entity_id or edge.target_id == entity_id:
                downstream.append(
                    LineageNode(
                        entity_type="edge",
                        entity_id=edge.edge_id,
                        title=f"{edge.source_id} {edge.pag_endpoint.value} {edge.target_id}",
                        detail=edge.effect_summary or f"u={edge.opinion_u:.2f}, c={edge.conflict_score:.2f}",
                    )
                )
        return LineageGraphReport(
            entity_id=entity_id,
            entity_type="node",
            title=node.name,
            upstream=upstream,
            downstream=downstream,
        )

    # Case 3: T2 HypothesisCard
    card = next((c for c in cards if c.hypothesis_id == entity_id), None)
    if card is not None:
        if card.parent_id:
            upstream.append(
                LineageNode(entity_type="hypothesis", entity_id=card.parent_id, title=f"父假说 {card.parent_id}")
            )
        if card.target_issue_id:
            iss = next((i for i in issues if i.issue_id == card.target_issue_id), None)
            if iss:
                upstream.append(
                    LineageNode(entity_type="issue", entity_id=iss.issue_id, title=iss.title, detail=iss.summary)
                )
        for eid in card.grounded_in.pag_edge_ids:
            if eid in t1.edges:
                e = t1.edges[eid]
                upstream.append(
                    LineageNode(
                        entity_type="edge",
                        entity_id=eid,
                        title=f"PAG 边 {e.source_id} {e.pag_endpoint.value} {e.target_id}",
                        detail=f"u={e.opinion_u:.2f}, c={e.conflict_score:.2f}",
                    )
                )
        for cref in card.grounded_in.claim_refs:
            _add_claim_upstream(cref.paper_id, cref.claim_id, cref.quote, cref.evidence_loc)
        for child in cards:
            if child.parent_id == entity_id:
                downstream.append(
                    LineageNode(
                        entity_type="hypothesis",
                        entity_id=child.hypothesis_id,
                        title=child.title,
                        meta={"status": child.status.value},
                    )
                )
        for rec in card.audit_records:
            downstream.append(
                LineageNode(
                    entity_type="audit",
                    entity_id=str(rec.get("audit_id") or rec.get("telemetry_id") or "audit"),
                    title=f"审计结果：{rec.get('verdict', card.status.value)}",
                    detail=str(rec.get("summary", "")),
                )
            )
        return LineageGraphReport(
            entity_id=entity_id,
            entity_type="hypothesis",
            title=card.title,
            upstream=upstream,
            downstream=downstream,
        )

    # Case 4: T3 PaperCard (upward trace: paper -> claims -> PAG edges -> hypotheses!)
    if entity_id in sources_map:
        src = sources_map[entity_id]
        for trp in src.triples:
            downstream.append(
                LineageNode(
                    entity_type="claim",
                    entity_id=trp.triple_id,
                    title=trp.statement or f"{trp.subject} {trp.predicate} {trp.obj}",
                    detail=trp.quote,
                    meta={"evidence_loc": trp.evidence_loc},
                )
            )
        for edge in t1.active_edges():
            if entity_id in edge.supporting_source_ids or any(c.paper_id == entity_id for c in edge.claim_refs):
                downstream.append(
                    LineageNode(
                        entity_type="edge",
                        entity_id=edge.edge_id,
                        title=f"支撑 PAG 边：{edge.source_id} {edge.pag_endpoint.value} {edge.target_id}",
                        detail=f"w_lit={edge.w_lit_post:.2f}, bf_conflict={edge.bf_conflict:.2f}",
                    )
                )
        for card in cards:
            if any(c.paper_id == entity_id for c in card.grounded_in.claim_refs):
                downstream.append(
                    LineageNode(
                        entity_type="hypothesis",
                        entity_id=card.hypothesis_id,
                        title=f"启发假说：{card.title}",
                        meta={"status": card.status.value},
                    )
                )
        return LineageGraphReport(
            entity_id=entity_id,
            entity_type="paper",
            title=src.title,
            upstream=upstream,
            downstream=downstream,
        )

    # Case 5: T3 AtomicClaim
    if entity_id in claims_map:
        src, trp = claims_map[entity_id]
        upstream.append(
            LineageNode(
                entity_type="paper",
                entity_id=src.source_id,
                title=f"{src.title} ({src.pub_year})",
                detail=src.venue,
                meta={"url": src.url},
            )
        )
        for edge in t1.active_edges():
            if any(c.claim_id == entity_id for c in edge.claim_refs):
                downstream.append(
                    LineageNode(
                        entity_type="edge",
                        entity_id=edge.edge_id,
                        title=f"{edge.source_id} {edge.pag_endpoint.value} {edge.target_id}",
                    )
                )
        return LineageGraphReport(
            entity_id=entity_id,
            entity_type="claim",
            title=trp.statement or f"{trp.subject} {trp.predicate} {trp.obj}",
            upstream=upstream,
            downstream=downstream,
        )

    # Case 6: T2 HypothesisSet
    hset = next((h for h in hsets if h.hypothesis_set_id == entity_id), None)
    if hset is not None:
        if hset.parent_objective_id:
            upstream.append(
                LineageNode(entity_type="objective", entity_id=hset.parent_objective_id, title=f"M1 研究目标 {hset.parent_objective_id}")
            )
        for ch in hset.competing_hypotheses:
            for eid in ch.grounded_in.pag_edge_ids:
                upstream.append(LineageNode(entity_type="edge", entity_id=eid, title=f"依据 PAG 边 {eid}"))
            for cref in ch.grounded_in.claim_refs:
                _add_claim_upstream(cref.paper_id, cref.claim_id, cref.quote, cref.evidence_loc)
        return LineageGraphReport(
            entity_id=entity_id,
            entity_type="hypothesis_set",
            title=hset.hypothesis_set_id,
            upstream=upstream,
            downstream=downstream,
        )

    raise KeyError(f"Unknown KB entity_id for lineage tracing: {entity_id}")
