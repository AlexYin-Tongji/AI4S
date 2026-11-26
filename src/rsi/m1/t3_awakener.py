"""M1 On-Demand Sparse T3 Cold Pool Awakener (hard-capped 3-5 items, CaMeL READ_RESTRICTED)."""

from __future__ import annotations

from typing import Dict, List

from rsi.kb.manager import KnowledgeBase
from rsi.kb.models import VariableNode
from rsi.m1.schemas import (
    CandidateSubgraph,
    M1EntryReason,
    T3AwakeningReport,
    T3EvidenceBrief,
    TriggerMode,
)
from rsi.types import CallerContext

MIN_T3_TOP_K = 3
MAX_T3_TOP_K = 5


class SparseT3Awakener:
    """Conditionally wakes T3 Cold Pool via HippoRAG-2 PPR only for high-tension subgraphs."""

    def __init__(
        self,
        u_threshold: float = 0.50,
        conflict_threshold: float = 0.30,
    ) -> None:
        self.u_threshold = u_threshold
        self.conflict_threshold = conflict_threshold

    def should_awaken(
        self,
        candidate: CandidateSubgraph,
        entry_reason: M1EntryReason,
    ) -> tuple[bool, str]:
        if entry_reason == M1EntryReason.ANOMALY_REENTRY or candidate.tension.has_anomaly:
            return True, "触发范式异常重入：唤醒 T3 寻找潜在调节/混杂变量"
        if candidate.tension.mean_conflict >= self.conflict_threshold or candidate.related_conflict_ids:
            return True, f"触发高冲突机理裂痕 (conflict={candidate.tension.mean_conflict:.2f})：唤醒 T3 定位分歧调节因子"
        if candidate.tension.mean_u >= self.u_threshold:
            return True, f"触发高无知盲区 (mean_u={candidate.tension.mean_u:.2f})：按需稀疏唤醒 T3 补充先验线索"
        return False, "当前子图无知度与冲突度均低于唤醒阈值，跳过 T3 以防止上下文污染"

    def awaken_if_needed(
        self,
        ctx: CallerContext,
        kb: KnowledgeBase,
        candidate: CandidateSubgraph,
        active_nodes: Dict[str, VariableNode],
        entry_reason: M1EntryReason,
        requested_top_k: int = 4,
    ) -> T3AwakeningReport:
        should_wake, reason = self.should_awaken(candidate, entry_reason)
        if not should_wake:
            return T3AwakeningReport(awakened=False, reason=reason, briefs=[])

        # Enforce strict 3-5 item sparse recall guardrail (Section 6.1)
        effective_k = max(MIN_T3_TOP_K, min(MAX_T3_TOP_K, int(requested_top_k)))

        node_names = [active_nodes[nid].name for nid in candidate.node_ids if nid in active_nodes]
        query_parts = [*node_names[:6], *candidate.suspected_moderators[:3]]
        if (
            entry_reason == M1EntryReason.ANOMALY_REENTRY
            or candidate.trigger_mode
            in (TriggerMode.PARADIGM_ANOMALY_RECOVERY, TriggerMode.HIGH_CONFLICT_MODERATOR_SPLIT)
        ):
            query_parts.append("异质性 调节变量 混杂 moderator heterogeneity confounder")
        query = " ".join(p for p in query_parts if p).strip() or candidate.title

        # Strictly calls sparse_recall using M1's CallerContext (READ_RESTRICTED)
        recall_hits = kb.t3.sparse_recall(ctx, query=query, top_k=effective_k)
        recall_hits = recall_hits[:MAX_T3_TOP_K]

        briefs: List[T3EvidenceBrief] = []
        for hit in recall_hits:
            s = hit.source
            triple_strs = [
                f"{t.subject} {t.predicate} {t.obj}"
                + (f" ({t.quantitative_value})" if t.quantitative_value is not None else "")
                for t in hit.matched_triples[:3]
            ]
            merged_tags: Dict[str, str] = {}
            for t in hit.matched_triples:
                merged_tags.update(t.boundary_tags)
            briefs.append(
                T3EvidenceBrief(
                    source_id=s.source_id,
                    title=s.title,
                    pub_year=s.pub_year,
                    grade=s.grade.value,
                    ess_single=s.ess_single,
                    recall_score=hit.score,
                    ppr_score=float(hit.score_breakdown.get("ppr", 0.0)),
                    matched_triples=triple_strs,
                    boundary_tags=merged_tags,
                )
            )

        return T3AwakeningReport(
            awakened=True,
            reason=reason,
            query_used=query,
            top_k_requested=effective_k,
            briefs=briefs,
        )
