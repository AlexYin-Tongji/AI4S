"""L4.1 Tri-Channel Hybrid Retriever: Bilingual BM25 + Dense Vector + Entity-Chunk-Citation PPR (RRF)."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
from rank_bm25 import BM25Okapi

from rsi.anchor.ledger import canonical_hash
from rsi.kb.info.embeddings import EmbeddingProvider
from rsi.kb.info.models import (
    AtomicClaim,
    ChunkRecallResult,
    ClaimRecallResult,
    DocumentChunk,
    InfoSource,
)
from rsi.kb.info.store import InformationStore
from rsi.types import CallerContext, ClaimType, ReadingDepth, SectionRole

RRF_K = 60.0


def tokenize_bilingual(text: str) -> List[str]:
    """Discipline-agnostic mixed English + Chinese tokenizer (ASCII words + CJK 1/2-grams)."""
    low = text.lower().strip()
    tokens: List[str] = []
    tokens.extend(re.findall(r"[a-z0-9_]{2,}", low))
    for chunk in re.findall(r"[\u4e00-\u9fff]+", low):
        if len(chunk) == 1:
            tokens.append(chunk)
        else:
            for i in range(len(chunk)):
                tokens.append(chunk[i])
                if i + 1 < len(chunk):
                    tokens.append(chunk[i : i + 2])
    return tokens


def _norm_entity(phrase: str) -> str:
    return re.sub(r"\s+", " ", phrase.strip().lower())


def _rrf_rank_map(scored_ids: Sequence[Tuple[str, float]]) -> Dict[str, float]:
    """Convert raw channel scores into Reciprocal Rank Fusion contributions."""
    ordered = sorted(scored_ids, key=lambda pair: pair[1], reverse=True)
    out: Dict[str, float] = {}
    for rank, (item_id, val) in enumerate(ordered, start=1):
        if val > 0:
            out[item_id] = 1.0 / (RRF_K + rank)
        else:
            out[item_id] = 0.0
    return out


class HybridRetriever:
    """Tri-channel hybrid retrieval (BM25 + Dense Embeddings + Entity/Chunk/Citation Graph PPR)."""

    def __init__(
        self,
        store: InformationStore,
        embedder: EmbeddingProvider,
        entity_synonym_threshold: float = 0.78,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.entity_synonym_threshold = entity_synonym_threshold
        self._graph_cache_key: Optional[str] = None
        self._graph_cache: Optional[Tuple[nx.Graph, Dict[str, np.ndarray]]] = None

    async def _ensure_chunk_embeddings(self, chunks: Sequence[DocumentChunk]) -> Dict[str, np.ndarray]:
        ids = [c.chunk_id for c in chunks]
        cached = self.store.load_chunk_embeddings(ids)
        missing = [c for c in chunks if c.chunk_id not in cached or cached[c.chunk_id].shape[0] != self.embedder.dim]
        if missing:
            texts = [f"{c.heading_path}\n{c.text}" for c in missing]
            mat = await self.embedder.embed_texts(texts)
            new_pairs = [(c.chunk_id, mat[i]) for i, c in enumerate(missing)]
            self.store.save_chunk_embeddings(new_pairs)
            for cid, vec in new_pairs:
                cached[cid] = vec
        return cached

    async def _ensure_claim_embeddings(self, claims: Sequence[AtomicClaim]) -> Dict[str, np.ndarray]:
        ids = [c.claim_id for c in claims]
        cached = self.store.load_claim_embeddings(ids)
        missing = [c for c in claims if c.claim_id not in cached or cached[c.claim_id].shape[0] != self.embedder.dim]
        if missing:
            texts = [
                f"{c.subject} {c.predicate} {c.obj}. {c.statement} {c.verbatim_quote} {c.quantitative_summary}"
                for c in missing
            ]
            mat = await self.embedder.embed_texts(texts)
            new_pairs = [(c.claim_id, mat[i]) for i, c in enumerate(missing)]
            self.store.save_claim_embeddings(new_pairs)
            for cid, vec in new_pairs:
                cached[cid] = vec
        return cached

    async def _get_or_build_graph(
        self,
        ctx: CallerContext,
        sources: Sequence[InfoSource],
        claims: Sequence[AtomicClaim],
    ) -> Tuple[nx.Graph, Dict[str, np.ndarray]]:
        """Build cached Entity-Chunk-Source-Citation heterogeneous graph with dynamic semantic synonym edges."""
        cit_pairs = self.store.list_internal_citation_pairs(ctx)
        cache_key = canonical_hash(
            {
                "sources": [(s.source_id, len(s.claims), s.tags) for s in sources],
                "claims": [c.claim_id for c in claims],
                "citations": cit_pairs,
                "dim": self.embedder.dim,
            }
        )
        if self._graph_cache_key == cache_key and self._graph_cache is not None:
            return self._graph_cache

        G = nx.Graph()
        source_ess = {s.source_id: max(0.25, s.ess_single) for s in sources}
        for s in sources:
            G.add_node(f"source::{s.source_id}", kind="source", source_id=s.source_id)

        entity_display: Dict[str, str] = {}
        for clm in claims:
            s_node = f"source::{clm.source_id}"
            c_node = f"chunk::{clm.chunk_id}" if clm.chunk_id else s_node
            if c_node not in G:
                G.add_node(c_node, kind="chunk", source_id=clm.source_id)
            if c_node != s_node:
                G.add_edge(s_node, c_node, kind="contains_chunk", weight=1.0)

            raw_ents = list(clm.extracted_entities) or [clm.subject, clm.obj]
            ent_nodes: List[str] = []
            for raw in raw_ents:
                norm = _norm_entity(raw)
                if not norm:
                    continue
                en = f"entity::{norm}"
                if en not in G:
                    G.add_node(en, kind="entity", label=raw)
                    entity_display[en] = raw
                ent_nodes.append(en)
                if G.has_edge(c_node, en):
                    G[c_node][en]["weight"] += 1.0
                else:
                    G.add_edge(c_node, en, kind="mentions", weight=1.0)

            rel_w = source_ess.get(clm.source_id, 0.5)
            for i in range(len(ent_nodes)):
                for j in range(i + 1, len(ent_nodes)):
                    u, v = ent_nodes[i], ent_nodes[j]
                    if u == v:
                        continue
                    if G.has_edge(u, v):
                        G[u][v]["weight"] += rel_w
                    else:
                        G.add_edge(u, v, kind="co_occurs", weight=rel_w)

        # Real citation edges between ingested sources
        for citing_sid, cited_sid in cit_pairs:
            u, v = f"source::{citing_sid}", f"source::{cited_sid}"
            if u in G and v in G and u != v:
                G.add_edge(u, v, kind="citation", weight=1.2)

        # Dynamic semantic synonym edges between entities (no hardcoded discipline dictionaries!)
        ent_keys = list(entity_display.keys())
        entity_vecs: Dict[str, np.ndarray] = {}
        if ent_keys:
            mat = await self.embedder.embed_texts([entity_display[k] for k in ent_keys])
            for idx, k in enumerate(ent_keys):
                entity_vecs[k] = mat[idx]
            if len(ent_keys) >= 2:
                sims = mat @ mat.T
                for i in range(len(ent_keys)):
                    for j in range(i + 1, len(ent_keys)):
                        sim = float(sims[i, j])
                        if sim >= self.entity_synonym_threshold and not G.has_edge(ent_keys[i], ent_keys[j]):
                            G.add_edge(ent_keys[i], ent_keys[j], kind="semantic_synonym", weight=sim)

        self._graph_cache_key = cache_key
        self._graph_cache = (G, entity_vecs)
        return G, entity_vecs

    def _run_ppr(
        self,
        G: nx.Graph,
        entity_vecs: Dict[str, np.ndarray],
        q_vec: np.ndarray,
        seed_nodes: Dict[str, float],
    ) -> Dict[str, float]:
        if G.number_of_nodes() == 0:
            return {}
        personalization = dict(seed_nodes)
        for en, evec in entity_vecs.items():
            if evec.shape == q_vec.shape:
                sim = float(np.dot(q_vec, evec))
                if sim >= 0.28:
                    personalization[en] = max(personalization.get(en, 0.0), sim)
        if not personalization:
            return {}
        total = sum(personalization.values())
        if total <= 0:
            return {}
        norm_pers = {k: v / total for k, v in personalization.items() if k in G}
        if not norm_pers:
            return {}
        try:
            return nx.pagerank(G, alpha=0.55, personalization=norm_pers, weight="weight")
        except nx.PowerIterationFailedConvergence:
            return {}

    async def retrieve_chunks(
        self,
        ctx: CallerContext,
        query: str,
        top_k: int = 8,
        section_roles: Optional[Sequence[SectionRole]] = None,
        source_ids: Optional[Sequence[str]] = None,
    ) -> List[ChunkRecallResult]:
        """Tri-channel hybrid retrieval over DocumentChunks with optional section/source filters."""
        sources = self.store.list_sources(ctx, include_banned=False)
        if not sources:
            return []
        source_map = {s.source_id: s for s in sources}
        if source_ids is not None:
            allowed_sids = set(source_ids)
            chunks = [
                c
                for c in self.store.list_chunks(ctx, section_roles=section_roles, include_banned=False)
                if c.source_id in allowed_sids and c.source_id in source_map
            ]
        else:
            chunks = [
                c
                for c in self.store.list_chunks(ctx, section_roles=section_roles, include_banned=False)
                if c.source_id in source_map
            ]
        if not chunks:
            return []

        # 1. BM25 sparse channel
        q_tokens = tokenize_bilingual(query)
        corpus_tokens = [tokenize_bilingual(f"{c.heading_path} {c.text}") or ["_empty_"] for c in chunks]
        bm25 = BM25Okapi(corpus_tokens)
        bm25_raw = bm25.get_scores(q_tokens) if q_tokens else np.zeros(len(chunks))
        max_bm25 = max(float(np.max(bm25_raw)), 1e-9)
        bm25_norm = {c.chunk_id: max(0.0, float(bm25_raw[i])) / max_bm25 for i, c in enumerate(chunks)}

        # 2. Dense semantic channel
        q_vec = (await self.embedder.embed_texts([query]))[0]
        emb_map = await self._ensure_chunk_embeddings(chunks)
        dense_raw: Dict[str, float] = {}
        for c in chunks:
            vec = emb_map.get(c.chunk_id)
            if vec is not None and vec.shape == q_vec.shape:
                dense_raw[c.chunk_id] = max(0.0, float(np.dot(q_vec, vec)))
            else:
                dense_raw[c.chunk_id] = 0.0

        # 3. Graph PPR multi-hop channel
        all_claims = self.store.list_claims(ctx, include_banned=False)
        G, entity_vecs = await self._get_or_build_graph(ctx, sources, all_claims)
        seeds: Dict[str, float] = {}
        for c in chunks:
            seed_w = 0.5 * bm25_norm[c.chunk_id] + 0.5 * dense_raw[c.chunk_id]
            if seed_w > 0.05:
                seeds[f"chunk::{c.chunk_id}"] = seed_w
                seeds[f"source::{c.source_id}"] = max(seeds.get(f"source::{c.source_id}", 0.0), seed_w * 0.5)
        ppr_scores = self._run_ppr(G, entity_vecs, q_vec, seeds)
        ppr_chunk: Dict[str, float] = {}
        for c in chunks:
            ppr_chunk[c.chunk_id] = ppr_scores.get(f"chunk::{c.chunk_id}", 0.0) + 0.35 * ppr_scores.get(
                f"source::{c.source_id}", 0.0
            )
        max_ppr = max(ppr_chunk.values(), default=0.0)
        max_ppr = max(max_ppr, 1e-9)
        ppr_norm = {cid: val / max_ppr for cid, val in ppr_chunk.items()}

        # Fuse with RRF + direct score + credibility bonus
        rrf_bm = _rrf_rank_map([(c.chunk_id, bm25_norm[c.chunk_id]) for c in chunks])
        rrf_dn = _rrf_rank_map([(c.chunk_id, dense_raw[c.chunk_id]) for c in chunks])
        rrf_pp = _rrf_rank_map([(c.chunk_id, ppr_norm[c.chunk_id]) for c in chunks])
        max_rrf = 3.0 / (RRF_K + 1.0)

        results: List[ChunkRecallResult] = []
        for c in chunks:
            src = source_map[c.source_id]
            rrf_combined = (rrf_bm[c.chunk_id] + rrf_dn[c.chunk_id] + rrf_pp[c.chunk_id]) / max_rrf
            direct = 0.35 * bm25_norm[c.chunk_id] + 0.40 * dense_raw[c.chunk_id] + 0.25 * ppr_norm[c.chunk_id]
            depth_bonus = 0.05 if src.reading_depth != ReadingDepth.ABSTRACT_ONLY else 0.0
            quality_bonus = 0.08 * src.quality_weight + depth_bonus
            final_score = 0.50 * direct + 0.40 * rrf_combined + quality_bonus
            results.append(
                ChunkRecallResult(
                    chunk=c,
                    source=src,
                    score=round(final_score, 6),
                    score_breakdown={
                        "bm25": round(bm25_norm[c.chunk_id], 4),
                        "dense": round(dense_raw[c.chunk_id], 4),
                        "ppr": round(ppr_norm[c.chunk_id], 4),
                        "rrf": round(rrf_combined, 4),
                        "quality_bonus": round(quality_bonus, 4),
                    },
                )
            )
        results.sort(key=lambda r: r.score, reverse=True)
        return results[: max(1, top_k)]

    async def retrieve_claims(
        self,
        ctx: CallerContext,
        query: str,
        top_k: int = 12,
        claim_types: Optional[Sequence[ClaimType]] = None,
        source_ids: Optional[Sequence[str]] = None,
    ) -> List[ClaimRecallResult]:
        """Tri-channel hybrid retrieval over distilled AtomicClaims."""
        sources = self.store.list_sources(ctx, include_banned=False)
        if not sources:
            return []
        source_map = {s.source_id: s for s in sources}
        claims = self.store.list_claims(ctx, claim_types=claim_types, include_banned=False)
        if source_ids is not None:
            allowed = set(source_ids)
            claims = [c for c in claims if c.source_id in allowed and c.source_id in source_map]
        else:
            claims = [c for c in claims if c.source_id in source_map]
        if not claims:
            return []

        q_tokens = tokenize_bilingual(query)
        claim_texts = [
            f"{c.subject} {c.predicate} {c.obj} {c.statement} {c.verbatim_quote} {c.quantitative_summary}"
            for c in claims
        ]
        bm25 = BM25Okapi([tokenize_bilingual(t) or ["_empty_"] for t in claim_texts])
        bm25_raw = bm25.get_scores(q_tokens) if q_tokens else np.zeros(len(claims))
        max_bm25 = max(float(np.max(bm25_raw)), 1e-9)
        bm25_norm = {c.claim_id: max(0.0, float(bm25_raw[i])) / max_bm25 for i, c in enumerate(claims)}

        q_vec = (await self.embedder.embed_texts([query]))[0]
        emb_map = await self._ensure_claim_embeddings(claims)
        dense_raw: Dict[str, float] = {}
        for c in claims:
            vec = emb_map.get(c.claim_id)
            dense_raw[c.claim_id] = max(0.0, float(np.dot(q_vec, vec))) if vec is not None and vec.shape == q_vec.shape else 0.0

        all_claims = self.store.list_claims(ctx, include_banned=False)
        G, entity_vecs = await self._get_or_build_graph(ctx, sources, all_claims)
        seeds: Dict[str, float] = {}
        for c in claims:
            w = 0.5 * bm25_norm[c.claim_id] + 0.5 * dense_raw[c.claim_id]
            if w > 0.05:
                if c.chunk_id:
                    seeds[f"chunk::{c.chunk_id}"] = max(seeds.get(f"chunk::{c.chunk_id}", 0.0), w)
                seeds[f"source::{c.source_id}"] = max(seeds.get(f"source::{c.source_id}", 0.0), w * 0.5)
        ppr_scores = self._run_ppr(G, entity_vecs, q_vec, seeds)
        ppr_claim: Dict[str, float] = {}
        for c in claims:
            ent_boost = max(
                (ppr_scores.get(f"entity::{_norm_entity(e)}", 0.0) for e in c.extracted_entities),
                default=0.0,
            )
            ppr_claim[c.claim_id] = (
                ppr_scores.get(f"chunk::{c.chunk_id}", 0.0)
                + 0.4 * ppr_scores.get(f"source::{c.source_id}", 0.0)
                + 0.6 * ent_boost
            )
        max_ppr = max(max(ppr_claim.values(), default=0.0), 1e-9)
        ppr_norm = {cid: v / max_ppr for cid, v in ppr_claim.items()}

        rrf_bm = _rrf_rank_map([(c.claim_id, bm25_norm[c.claim_id]) for c in claims])
        rrf_dn = _rrf_rank_map([(c.claim_id, dense_raw[c.claim_id]) for c in claims])
        rrf_pp = _rrf_rank_map([(c.claim_id, ppr_norm[c.claim_id]) for c in claims])
        max_rrf = 3.0 / (RRF_K + 1.0)

        results: List[ClaimRecallResult] = []
        for c in claims:
            src = source_map[c.source_id]
            rrf_combined = (rrf_bm[c.claim_id] + rrf_dn[c.claim_id] + rrf_pp[c.claim_id]) / max_rrf
            direct = 0.35 * bm25_norm[c.claim_id] + 0.40 * dense_raw[c.claim_id] + 0.25 * ppr_norm[c.claim_id]
            quality_bonus = 0.08 * src.quality_weight + 0.04 * c.confidence
            final_score = 0.50 * direct + 0.40 * rrf_combined + quality_bonus
            results.append(
                ClaimRecallResult(
                    claim=c,
                    source=src,
                    score=round(final_score, 6),
                    score_breakdown={
                        "bm25": round(bm25_norm[c.claim_id], 4),
                        "dense": round(dense_raw[c.claim_id], 4),
                        "ppr": round(ppr_norm[c.claim_id], 4),
                        "rrf": round(rrf_combined, 4),
                        "quality_bonus": round(quality_bonus, 4),
                    },
                )
            )
        results.sort(key=lambda r: r.score, reverse=True)
        return results[: max(1, top_k)]
