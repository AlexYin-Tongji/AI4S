"""L4.2 RAPTOR-Lite Hierarchical Topic Tree Builder (Level 0 Source -> Level 1 Theme Cluster -> Level 2 Landscape)."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence
from uuid import uuid4

import numpy as np
from pydantic import BaseModel, Field

from rsi.kb.info.embeddings import EmbeddingProvider
from rsi.kb.info.models import (
    InfoSource,
    ResearchWorkingMemory,
    TopicLandscapeView,
    TopicTreeNode,
)
from rsi.kb.info.store import InformationStore
from rsi.llm.gateway import LLMGateway
from rsi.types import CallerContext


class _ClusterSynthesis(BaseModel):
    title: str
    summary: str
    consensus_points: List[str] = Field(default_factory=list)
    open_tensions: List[str] = Field(default_factory=list)
    key_claim_ids: List[str] = Field(default_factory=list)


_CLUSTER_SYNTHESIS_SYSTEM = """你是科研知识库 L4 信息层的主题树摘要器（RAPTOR Topic Synthesizer）。
你会收到同一子主题下多篇已清洗文献的实质摘要、原子论断与局限。请提炼为一个高密度的主题摘要节点：
1. summary：简明概括该子主题的核心发现、方法脉络与定量范围（3-5 句）；
2. consensus_points：多篇文献共同支持的共识点（标注 source_id）；
3. open_tensions：文献间的分歧、未解机理或显著边界局限（供上层 L2 因果图与 L3 提问引擎直接消费）；
4. key_claim_ids：挑出最具代表性的 3-8 个 claim_id。"""

_ROOT_SYNTHESIS_SYSTEM = """你是科研知识库 L4 信息层的全局景观综述器（Landscape Synthesizer）。
请将多个子主题摘要节点综合为一份课题全局知识版图（Level 2 Root）：
1. summary：概括整个研究领域的证据格局、主干机制脉络与数据现状；
2. consensus_points：跨子主题的稳健共识；
3. open_tensions：最值得上层（L2 因果世界模型 & L3 问题/假设层）重点攻关的核心矛盾、黑箱与盲区。"""


class TopicTreeBuilder:
    """Builds a 3-level RAPTOR-lite summary tree over distilled L4 sources & claims."""

    def __init__(
        self,
        store: InformationStore,
        embedder: EmbeddingProvider,
        llm: Optional[LLMGateway] = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.llm = llm

    async def _assign_sources_to_groups(
        self,
        sources: Sequence[InfoSource],
        memory: Optional[ResearchWorkingMemory],
    ) -> Dict[str, Tuple[str, Optional[str], List[InfoSource]]]:
        """Group sources by ResearchFacet similarity (when available) or lightweight cosine clustering."""
        if not sources:
            return {}

        src_texts = [
            f"{s.title}. {s.abstract_summary} {s.method_summary} {s.key_results_summary}"
            for s in sources
        ]
        src_vecs = await self.embedder.embed_texts(src_texts)

        # Case 1: Facet-guided clustering from DeepResearch WorkingMemory
        if memory and memory.facets:
            facet_texts = [
                f"{f.title}. {f.perspective}. {' '.join(f.synthesized_findings[:3])}"
                for f in memory.facets
            ]
            facet_vecs = await self.embedder.embed_texts(facet_texts)
            sims = src_vecs @ facet_vecs.T  # shape (N_src, N_facet)
            buckets: Dict[int, List[InfoSource]] = defaultdict(list)
            for idx, src in enumerate(sources):
                best_f = int(np.argmax(sims[idx]))
                buckets[best_f].append(src)
            groups: Dict[str, Tuple[str, Optional[str], List[InfoSource]]] = {}
            for f_idx, members in sorted(buckets.items()):
                facet = memory.facets[f_idx]
                groups[facet.facet_id] = (facet.title, facet.facet_id, members)
            return groups

        # Case 2: Unsupervised greedy cosine clustering (discipline-agnostic fallback)
        centroids: List[np.ndarray] = []
        clusters: List[List[InfoSource]] = []
        threshold = 0.42
        max_clusters = min(5, max(1, (len(sources) + 2) // 3))
        for idx, src in enumerate(sources):
            vec = src_vecs[idx]
            best_c = -1
            best_sim = -1.0
            for c_idx, cent in enumerate(centroids):
                sim = float(np.dot(vec, cent))
                if sim > best_sim:
                    best_sim = sim
                    best_c = c_idx
            if best_c >= 0 and (best_sim >= threshold or len(clusters) >= max_clusters):
                clusters[best_c].append(src)
                new_cent = centroids[best_c] + vec
                nrm = float(np.linalg.norm(new_cent))
                centroids[best_c] = new_cent / nrm if nrm > 1e-9 else new_cent
            else:
                centroids.append(vec.copy())
                clusters.append([src])

        groups = {}
        for i, members in enumerate(clusters, start=1):
            gid = f"cluster_{i}"
            groups[gid] = (f"主题簇 {i}：{members[0].title[:36]}", None, members)
        return groups

    async def _synthesize_cluster(
        self,
        topic: str,
        cluster_title: str,
        members: Sequence[InfoSource],
    ) -> _ClusterSynthesis:
        valid_claim_ids = [c.claim_id for s in members for c in s.claims]
        if self.llm is None:
            consensus = [f"[{s.source_id}] {s.key_results_summary or s.abstract_summary[:140]}" for s in members[:4]]
            tensions = [lim for s in members for lim in s.limitations[:2]][:6]
            return _ClusterSynthesis(
                title=cluster_title,
                summary=f"围绕「{cluster_title}」汇集了 {len(members)} 篇文献，覆盖 {len(valid_claim_ids)} 条原子论断。",
                consensus_points=consensus,
                open_tensions=tensions,
                key_claim_ids=valid_claim_ids[:6],
            )

        member_brief = "\n".join(
            f"- [{s.source_id}] ({s.pub_year}, {s.study_design.value}, {s.reading_depth.value}) {s.title}\n"
            f"  摘要/方法：{s.abstract_summary[:220]} | {s.method_summary[:180]}\n"
            f"  结果：{s.key_results_summary[:240]}\n"
            f"  局限：{'; '.join(s.limitations[:3]) or '无'}\n"
            f"  论断：" + "; ".join(f"[{c.claim_id}] {c.statement or f'{c.subject} {c.predicate} {c.obj}'}" for c in s.claims[:4])
            for s in members[:12]
        )
        syn = await self.llm.privileged.complete_structured(
            system_prompt=_CLUSTER_SYNTHESIS_SYSTEM,
            user_prompt=(
                f"总课题：{topic}\n子主题：{cluster_title}\n"
                f"本组清洗后文献证据（共 {len(members)} 篇）：\n{member_brief}"
            ),
            schema_cls=_ClusterSynthesis,
            call_tag="l4_topic_cluster_synth",
        )
        # Keep only real claim IDs
        valid_set = set(valid_claim_ids)
        clean_cids = [cid for cid in syn.key_claim_ids if cid in valid_set] or valid_claim_ids[:6]
        return syn.model_copy(update={"key_claim_ids": clean_cids})

    async def build_tree(
        self,
        ctx: CallerContext,
        research_topic: str,
        memory: Optional[ResearchWorkingMemory] = None,
    ) -> TopicLandscapeView:
        """Build & persist Level 0 -> Level 1 -> Level 2 topic tree and return TopicLandscapeView."""
        sources = self.store.list_sources(ctx, include_banned=False)
        chunks = self.store.list_chunks(ctx, include_banned=False)
        claims = self.store.list_claims(ctx, include_banned=False)
        if not sources:
            return TopicLandscapeView(source_count=0, chunk_count=0, claim_count=0)

        groups = await self._assign_sources_to_groups(sources, memory)
        root_id = f"top_root_{uuid4().hex[:8]}"
        all_nodes: List[TopicTreeNode] = []
        cluster_nodes: List[TopicTreeNode] = []

        for _, (title, facet_id, members) in groups.items():
            cluster_id = f"top_l1_{uuid4().hex[:8]}"
            syn = await self._synthesize_cluster(research_topic, title, members)
            leaf_ids: List[str] = []
            for s in members:
                leaf_id = f"top_l0_{s.source_id}"
                leaf_ids.append(leaf_id)
                all_nodes.append(
                    TopicTreeNode(
                        node_id=leaf_id,
                        level=0,
                        parent_id=cluster_id,
                        facet_id=facet_id,
                        title=s.title,
                        summary=s.key_results_summary or s.abstract_summary or s.title,
                        consensus_points=[c.statement for c in s.claims[:3] if c.statement],
                        open_tensions=s.limitations[:3],
                        member_source_ids=[s.source_id],
                        key_claim_ids=[c.claim_id for c in s.claims[:5]],
                    )
                )

            c_node = TopicTreeNode(
                node_id=cluster_id,
                level=1,
                parent_id=root_id,
                facet_id=facet_id,
                title=syn.title or title,
                summary=syn.summary,
                consensus_points=syn.consensus_points,
                open_tensions=syn.open_tensions,
                member_source_ids=[s.source_id for s in members],
                key_claim_ids=syn.key_claim_ids,
                child_node_ids=leaf_ids,
            )
            cluster_nodes.append(c_node)
            all_nodes.append(c_node)

        # Level 2 Global Landscape Root
        if self.llm is not None and cluster_nodes:
            clusters_brief = "\n".join(
                f"- [{c.node_id}] {c.title}（{len(c.member_source_ids)} 篇）\n"
                f"  综述：{c.summary}\n"
                f"  共识：{'; '.join(c.consensus_points[:3])}\n"
                f"  张力/分歧：{'; '.join(c.open_tensions[:3])}"
                for c in cluster_nodes
            )
            contradictions_brief = ""
            if memory and memory.contradictions:
                contradictions_brief = "\n已识别跨文献矛盾：\n" + "\n".join(
                    f"- {ct.topic}: {ct.side_a_summary} VS {ct.side_b_summary}"
                    for ct in memory.contradictions[:6]
                )
            root_syn = await self.llm.privileged.complete_structured(
                system_prompt=_ROOT_SYNTHESIS_SYSTEM,
                user_prompt=(
                    f"研究课题：{research_topic}\n"
                    f"文献总数：{len(sources)} | 分块总数：{len(chunks)} | 原子论断数：{len(claims)}\n"
                    f"子主题综述：\n{clusters_brief}{contradictions_brief}"
                ),
                schema_cls=_ClusterSynthesis,
                call_tag="l4_topic_root_synth",
            )
            root_node = TopicTreeNode(
                node_id=root_id,
                level=2,
                parent_id=None,
                title=root_syn.title or f"研究景观：{research_topic[:48]}",
                summary=root_syn.summary,
                consensus_points=root_syn.consensus_points,
                open_tensions=root_syn.open_tensions,
                member_source_ids=[s.source_id for s in sources],
                key_claim_ids=[cid for c in cluster_nodes for cid in c.key_claim_ids][:12],
                child_node_ids=[c.node_id for c in cluster_nodes],
            )
        else:
            root_node = TopicTreeNode(
                node_id=root_id,
                level=2,
                parent_id=None,
                title=f"研究景观：{research_topic[:48]}",
                summary=f"共沉淀 {len(sources)} 篇文献、{len(chunks)} 个章节分块与 {len(claims)} 条原子论断，分为 {len(cluster_nodes)} 个子主题。",
                consensus_points=[p for c in cluster_nodes for p in c.consensus_points[:2]][:6],
                open_tensions=[t for c in cluster_nodes for t in c.open_tensions[:2]][:6],
                member_source_ids=[s.source_id for s in sources],
                key_claim_ids=[cid for c in cluster_nodes for cid in c.key_claim_ids][:12],
                child_node_ids=[c.node_id for c in cluster_nodes],
            )

        all_nodes.append(root_node)
        node_texts = [f"{n.title}. {n.summary} {' '.join(n.open_tensions)}" for n in all_nodes]
        mat = await self.embedder.embed_texts(node_texts)
        emb_map = {n.node_id: mat[i] for i, n in enumerate(all_nodes)}
        self.store.save_topic_tree(ctx, all_nodes, embeddings=emb_map)

        return TopicLandscapeView(
            root=root_node,
            clusters=cluster_nodes,
            source_count=len(sources),
            chunk_count=len(chunks),
            claim_count=len(claims),
            contradictions=list(memory.contradictions) if memory else [],
        )

    def get_landscape(self, ctx: CallerContext) -> TopicLandscapeView:
        """Load persisted RAPTOR landscape overview without re-calling LLM."""
        sources = self.store.list_sources(ctx, include_banned=False)
        chunks = self.store.list_chunks(ctx, include_banned=False)
        claims = self.store.list_claims(ctx, include_banned=False)
        nodes = self.store.list_topic_nodes(ctx)
        root = next((n for n in nodes if n.level == 2), None)
        clusters = [n for n in nodes if n.level == 1]
        memory = self.store.load_working_memory(ctx)
        return TopicLandscapeView(
            root=root,
            clusters=clusters,
            source_count=len(sources),
            chunk_count=len(chunks),
            claim_count=len(claims),
            contradictions=list(memory.contradictions) if memory else [],
        )
