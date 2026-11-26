"""T3 External Literature & Public Dataset Cold Pool with HippoRAG 2-style PPR Sparse Recall.

Inspired by HippoRAG 2 (Passage + Phrase nodes, Relation/Context/Synonym edges,
Personalized PageRank with damping alpha=0.5) combined with BM25 lexical matching
and strict GRADE / Power Prior ESS capping.
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
from rank_bm25 import BM25Okapi

from rsi.anchor.camel_guard import CaMeLGuard
from rsi.anchor.ledger import ImmutableEventLedger
from rsi.anchor.math_engine import cap_total_literature_ess, compute_grade_power_prior_ess
from rsi.kb.models import EvidenceClaimTriple, LiteratureSource, PublicDatasetMeta, T3RecallResult
from rsi.types import ActionKind, CallerContext, ResourceKind

BANNED_TAG = "BANNED_BY_HUMAN"
CONFLICT_DOMAIN_TAG = "CONFLICTS_WITH_LOCAL_DOMAIN"
MAX_SPARSE_TOP_K = 10


def _tokenize_bilingual(text: str) -> List[str]:
    """Tokenize mixed English + Chinese text into words and CJK bigrams/unigrams."""
    text = text.lower().strip()
    tokens: List[str] = []
    # Latin/alphanumeric words
    tokens.extend(re.findall(r"[a-z0-9_]{2,}", text))
    # CJK characters + overlapping bigrams for robust Chinese phrase matching
    for chunk in re.findall(r"[\u4e00-\u9fff]+", text):
        if len(chunk) == 1:
            tokens.append(chunk)
        else:
            for i in range(len(chunk)):
                tokens.append(chunk[i])
                if i + 1 < len(chunk):
                    tokens.append(chunk[i : i + 2])
    return tokens


def _char_ngram_vec(text: str) -> Counter[str]:
    cleaned = re.sub(r"\s+", " ", text.lower().strip())
    if not cleaned:
        return Counter()
    grams: Counter[str] = Counter()
    for n in (2, 3):
        if len(cleaned) >= n:
            for i in range(len(cleaned) - n + 1):
                g = cleaned[i : i + n]
                if g.strip():
                    grams[g] += 1
    if not grams:
        grams[cleaned] = 1
    return grams


def _cosine_counter(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    common = set(a.keys()) & set(b.keys())
    if not common:
        return 0.0
    dot = sum(a[k] * b[k] for k in common)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _norm_phrase(phrase: str) -> str:
    return re.sub(r"\s+", " ", phrase.strip().lower())


class T3ColdPool:
    """Quarantined external literature & public dataset store with HippoRAG 2 PPR sparse recall."""

    def __init__(
        self,
        db_path: Path,
        ledger: ImmutableEventLedger,
        ess_max_single: float = 2.0,
        ess_max_total: float = 5.0,
        synonym_threshold: float = 0.55,
    ) -> None:
        self.db_path = db_path
        self.ledger = ledger
        self.ess_max_single = ess_max_single
        self.ess_max_total = ess_max_total
        self.synonym_threshold = synonym_threshold
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS t3_sources (
                    source_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS t3_public_datasets (
                    dataset_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL
                );
                """
            )

    def ingest_source(
        self,
        ctx: CallerContext,
        source: LiteratureSource,
        current_year: Optional[int] = None,
    ) -> LiteratureSource:
        """Ingest a Q-LLM-quarantined literature record with deterministic GRADE -> ESS calculation."""
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T3_COLD_POOL, ActionKind.WRITE_QUARANTINED)
        CaMeLGuard.assert_quarantined_provenance(source.quarantine_verified)

        now_year = current_year or datetime.now(timezone.utc).year
        g_w, gamma, ess = compute_grade_power_prior_ess(
            grade=source.grade,
            pub_year=source.pub_year,
            current_year=now_year,
            sample_size=source.sample_size,
            domain_match=source.domain_match,
            ess_max_single=self.ess_max_single,
        )
        normalized_triples = [
            t.model_copy(update={"source_id": source.source_id}) for t in source.triples
        ]
        enriched = source.model_copy(
            update={
                "g_weight": round(g_w, 6),
                "gamma_discount": round(gamma, 6),
                "ess_single": round(ess, 6),
                "triples": normalized_triples,
            }
        )
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO t3_sources (source_id, payload_json) VALUES (?, ?)",
                (enriched.source_id, enriched.model_dump_json()),
            )
        self.ledger.append(
            "T3",
            ctx.role.value,
            "INGEST_QUARANTINED_SOURCE",
            {
                "source_id": enriched.source_id,
                "title": enriched.title,
                "grade": enriched.grade.value,
                "ess_single": enriched.ess_single,
                "verification_status": enriched.verification_status.value,
            },
        )
        return enriched

    def ingest_public_dataset(
        self,
        ctx: CallerContext,
        dataset: PublicDatasetMeta,
    ) -> PublicDatasetMeta:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T3_COLD_POOL, ActionKind.WRITE_QUARANTINED)
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO t3_public_datasets (dataset_id, payload_json) VALUES (?, ?)",
                (dataset.dataset_id, dataset.model_dump_json()),
            )
        self.ledger.append("T3", ctx.role.value, "INGEST_PUBLIC_DATASET", dataset.model_dump(mode="json"))
        return dataset

    def tag_source(self, ctx: CallerContext, source_id: str, tag: str) -> LiteratureSource:
        """Append audit/governance tags (e.g. BANNED_BY_HUMAN, CONFLICTS_WITH_LOCAL_DOMAIN) without deleting."""
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T3_COLD_POOL, ActionKind.WRITE_QUARANTINED)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM t3_sources WHERE source_id = ?",
                (source_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown T3 source_id: {source_id}")
            src = LiteratureSource.model_validate_json(row["payload_json"])
            new_tags = sorted(set([*src.tags, tag]))
            updated = src.model_copy(update={"tags": new_tags})
            conn.execute(
                "UPDATE t3_sources SET payload_json = ? WHERE source_id = ?",
                (updated.model_dump_json(), source_id),
            )
        self.ledger.append(
            "T3", ctx.role.value, "TAG_SOURCE", {"source_id": source_id, "tag": tag}
        )
        return updated

    def list_sources(
        self,
        ctx: CallerContext,
        include_banned: bool = False,
    ) -> List[LiteratureSource]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T3_COLD_POOL, ActionKind.READ)
        with self._connect() as conn:
            rows = conn.execute("SELECT payload_json FROM t3_sources ORDER BY rowid ASC").fetchall()
        sources = [LiteratureSource.model_validate_json(r["payload_json"]) for r in rows]
        if not include_banned:
            sources = [s for s in sources if BANNED_TAG not in s.tags]
        return sources

    def list_public_datasets(self, ctx: CallerContext) -> List[PublicDatasetMeta]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T3_COLD_POOL, ActionKind.READ)
        with self._connect() as conn:
            rows = conn.execute("SELECT payload_json FROM t3_public_datasets ORDER BY rowid ASC").fetchall()
        return [PublicDatasetMeta.model_validate_json(r["payload_json"]) for r in rows]

    def compute_capped_ess(self, ctx: CallerContext, source_ids: List[str]) -> float:
        """Compute total literature ESS capped at ess_max_total (default 5.0)."""
        sources = {s.source_id: s for s in self.list_sources(ctx, include_banned=False)}
        ess_vals = [sources[sid].ess_single for sid in source_ids if sid in sources]
        return cap_total_literature_ess(ess_vals, ess_max_total=self.ess_max_total)

    def _build_hipporag2_graph(
        self,
        sources: List[LiteratureSource],
    ) -> Tuple[nx.Graph, Dict[str, Counter[str]], Dict[str, str]]:
        """Build HippoRAG 2 unified graph: passage nodes + phrase nodes + relation/context/synonym edges."""
        G = nx.Graph()
        phrase_vecs: Dict[str, Counter[str]] = {}
        phrase_display: Dict[str, str] = {}

        for src in sources:
            p_node = f"passage::{src.source_id}"
            G.add_node(p_node, kind="passage", source_id=src.source_id, ess=src.ess_single)
            for trp in src.triples:
                subj_norm = _norm_phrase(trp.subject)
                obj_norm = _norm_phrase(trp.obj)
                if not subj_norm or not obj_norm:
                    continue
                s_node = f"phrase::{subj_norm}"
                o_node = f"phrase::{obj_norm}"
                for pn, raw_label in ((s_node, trp.subject), (o_node, trp.obj)):
                    if pn not in G:
                        G.add_node(pn, kind="phrase", label=raw_label)
                        phrase_vecs[pn] = _char_ngram_vec(raw_label)
                        phrase_display[pn] = raw_label

                # Relation edge between phrase nodes
                rel_w = max(0.2, src.ess_single)
                if G.has_edge(s_node, o_node):
                    G[s_node][o_node]["weight"] += rel_w
                else:
                    G.add_edge(s_node, o_node, kind="relation", weight=rel_w)

                # Context edges linking passage node directly to phrase nodes (HippoRAG 2 core)
                for pn in (s_node, o_node):
                    if G.has_edge(p_node, pn):
                        G[p_node][pn]["weight"] += 1.0
                    else:
                        G.add_edge(p_node, pn, kind="context", weight=1.0)

        # Synonym edges connecting semantically/lexically close phrase nodes
        phrase_nodes = list(phrase_vecs.keys())
        for i in range(len(phrase_nodes)):
            u = phrase_nodes[i]
            vu = phrase_vecs[u]
            for j in range(i + 1, len(phrase_nodes)):
                v = phrase_nodes[j]
                if G.has_edge(u, v):
                    continue
                sim = _cosine_counter(vu, phrase_vecs[v])
                if sim >= self.synonym_threshold:
                    G.add_edge(u, v, kind="synonym", weight=sim)

        return G, phrase_vecs, phrase_display

    def sparse_recall(
        self,
        ctx: CallerContext,
        query: str,
        top_k: int = 5,
    ) -> List[T3RecallResult]:
        """Sparse Top-k on-demand recall via HippoRAG 2 PPR + BM25 (hard capped to prevent context pollution)."""
        try:
            CaMeLGuard.assert_allowed(ctx, ResourceKind.T3_COLD_POOL, ActionKind.READ_RESTRICTED)
        except Exception:
            CaMeLGuard.assert_allowed(ctx, ResourceKind.T3_COLD_POOL, ActionKind.READ)

        capped_k = max(1, min(int(top_k), MAX_SPARSE_TOP_K))
        with self._connect() as conn:
            rows = conn.execute("SELECT payload_json FROM t3_sources ORDER BY rowid ASC").fetchall()
        sources = [
            s
            for s in (LiteratureSource.model_validate_json(r["payload_json"]) for r in rows)
            if BANNED_TAG not in s.tags
        ]
        if not sources:
            return []

        # 1. BM25 + char n-gram passage scoring
        q_tokens = _tokenize_bilingual(query)
        q_vec = _char_ngram_vec(query)
        corpus_tokens: List[List[str]] = []
        passage_texts: List[str] = []
        for s in sources:
            triple_txt = " ".join(f"{t.subject} {t.predicate} {t.obj} {t.quote}" for t in s.triples)
            full_txt = f"{s.title} {s.abstract_summary} {triple_txt}"
            passage_texts.append(full_txt)
            corpus_tokens.append(_tokenize_bilingual(full_txt) or ["_empty_"])

        bm25 = BM25Okapi(corpus_tokens)
        bm25_raw = bm25.get_scores(q_tokens) if q_tokens else [0.0] * len(sources)
        max_bm25 = max(float(max(bm25_raw)), 1e-9)

        # 2. HippoRAG 2 unified graph + Personalized PageRank (alpha=0.5)
        G, phrase_vecs, _ = self._build_hipporag2_graph(sources)
        personalization: Dict[str, float] = {}
        passage_lex_scores: Dict[str, float] = {}

        for idx, s in enumerate(sources):
            p_node = f"passage::{s.source_id}"
            bm_norm = max(0.0, float(bm25_raw[idx])) / max_bm25
            char_sim = _cosine_counter(q_vec, _char_ngram_vec(passage_texts[idx]))
            lex = 0.65 * bm_norm + 0.35 * char_sim
            passage_lex_scores[s.source_id] = lex
            if lex > 0.02:
                personalization[p_node] = lex * 0.5  # passage seed weight (HippoRAG 2 damping)

        for pn, pvec in phrase_vecs.items():
            sim = _cosine_counter(q_vec, pvec)
            if sim >= 0.25:
                personalization[pn] = sim

        ppr_scores: Dict[str, float] = {}
        if G.number_of_nodes() > 0 and personalization:
            total_seed = sum(personalization.values())
            norm_pers = {k: v / total_seed for k, v in personalization.items()}
            try:
                ppr_scores = nx.pagerank(G, alpha=0.5, personalization=norm_pers, weight="weight")
            except nx.PowerIterationFailedConvergence:
                ppr_scores = {}

        max_ppr = max((ppr_scores.get(f"passage::{s.source_id}", 0.0) for s in sources), default=0.0)
        max_ppr = max(max_ppr, 1e-9)

        results: List[T3RecallResult] = []
        for s in sources:
            ppr_norm = ppr_scores.get(f"passage::{s.source_id}", 0.0) / max_ppr
            lex = passage_lex_scores[s.source_id]
            grade_bonus = 0.15 * s.g_weight
            final_score = 0.50 * ppr_norm + 0.35 * lex + grade_bonus

            # Select best-matching triples within this source
            scored_triples: List[Tuple[float, EvidenceClaimTriple]] = []
            for t in s.triples:
                t_sim = _cosine_counter(q_vec, _char_ngram_vec(f"{t.subject} {t.predicate} {t.obj} {t.quote}"))
                scored_triples.append((t_sim, t))
            scored_triples.sort(key=lambda pair: pair[0], reverse=True)
            top_triples = [t for _, t in scored_triples[:3]]

            results.append(
                T3RecallResult(
                    source=s,
                    score=round(final_score, 6),
                    matched_triples=top_triples,
                    score_breakdown={
                        "ppr": round(ppr_norm, 4),
                        "lexical": round(lex, 4),
                        "grade_bonus": round(grade_bonus, 4),
                    },
                )
            )

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:capped_k]
