"""L4.0 Layered Persistence Store: SQLite (sources/chunks/claims/citations/topic_tree/sessions) + documents/ vault."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from rsi.anchor.camel_guard import CaMeLGuard
from rsi.anchor.ledger import ImmutableEventLedger, canonical_hash
from rsi.anchor.math_engine import cap_total_literature_ess, compute_universal_literature_ess
from rsi.kb.info.embeddings import decode_embedding, encode_embedding
from rsi.kb.info.models import (
    AtomicClaim,
    CitationEdge,
    CitationNeighborhood,
    DeepResearchRoundSummary,
    DocumentChunk,
    InfoSource,
    PublicDatasetRecord,
    ResearchStepPlan,
    ResearchWorkingMemory,
    TopicTreeNode,
)
from rsi.types import ActionKind, CallerContext, ClaimType, ResourceKind, SectionRole

BANNED_TAG = "BANNED_BY_HUMAN"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class InformationStore:
    """Persistent, CaMeL-guarded storage backend for Layer 4 (Information Layer)."""

    def __init__(
        self,
        project_dir: Path,
        db_path: Path,
        ledger: ImmutableEventLedger,
        ess_max_single: float = 2.0,
        ess_max_total: float = 5.0,
    ) -> None:
        self.project_dir = project_dir
        self.documents_dir = project_dir / "documents"
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        self.raw_documents_dir = self.documents_dir / "raw"
        self.raw_documents_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.ledger = ledger
        self.ess_max_single = ess_max_single
        self.ess_max_total = ess_max_total
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS l4_sources (
                    source_id TEXT PRIMARY KEY,
                    doi TEXT,
                    arxiv_id TEXT,
                    pmcid TEXT,
                    pub_year INTEGER NOT NULL,
                    source_tier TEXT NOT NULL,
                    study_design TEXT NOT NULL,
                    reading_depth TEXT NOT NULL,
                    ess_single REAL NOT NULL,
                    verification_status TEXT NOT NULL,
                    raw_doc_path TEXT,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS l4_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    section_role TEXT NOT NULL,
                    heading_path TEXT NOT NULL,
                    order_index INTEGER NOT NULL,
                    token_estimate INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    text TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    embedding_blob BLOB,
                    FOREIGN KEY (source_id) REFERENCES l4_sources(source_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_l4_chunks_source ON l4_chunks(source_id, order_index);
                CREATE INDEX IF NOT EXISTS idx_l4_chunks_section ON l4_chunks(section_role);

                CREATE TABLE IF NOT EXISTS l4_claims (
                    claim_id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    claim_type TEXT NOT NULL,
                    effect_direction TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    embedding_blob BLOB,
                    FOREIGN KEY (source_id) REFERENCES l4_sources(source_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_l4_claims_source ON l4_claims(source_id);
                CREATE INDEX IF NOT EXISTS idx_l4_claims_chunk ON l4_claims(chunk_id);

                CREATE TABLE IF NOT EXISTS l4_citation_edges (
                    citing_source_id TEXT NOT NULL,
                    cited_key TEXT NOT NULL,
                    cited_source_id TEXT,
                    direction TEXT NOT NULL,
                    PRIMARY KEY (citing_source_id, cited_key)
                );

                CREATE TABLE IF NOT EXISTS l4_topic_nodes (
                    node_id TEXT PRIMARY KEY,
                    level INTEGER NOT NULL,
                    parent_id TEXT,
                    facet_id TEXT,
                    title TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    embedding_blob BLOB
                );

                CREATE TABLE IF NOT EXISTS l4_public_datasets (
                    dataset_id TEXT PRIMARY KEY,
                    source_id TEXT,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS l4_documents (
                    source_id TEXT PRIMARY KEY,
                    full_markdown TEXT NOT NULL,
                    original_file_path TEXT,
                    original_mime TEXT,
                    original_sha256 TEXT,
                    fulltext_origin TEXT NOT NULL DEFAULT '',
                    byte_size INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (source_id) REFERENCES l4_sources(source_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS l4_research_sessions (
                    session_id TEXT PRIMARY KEY,
                    research_topic TEXT NOT NULL,
                    status TEXT NOT NULL,
                    latest_round INTEGER NOT NULL,
                    memory_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS l4_research_rounds (
                    session_id TEXT NOT NULL,
                    round_num INTEGER NOT NULL,
                    plan_json TEXT NOT NULL,
                    memory_json TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (session_id, round_num)
                );
                """
            )

    def _assert_read(self, ctx: CallerContext) -> None:
        try:
            CaMeLGuard.assert_allowed(ctx, ResourceKind.T3_COLD_POOL, ActionKind.READ)
        except Exception:
            CaMeLGuard.assert_allowed(ctx, ResourceKind.T3_COLD_POOL, ActionKind.READ_RESTRICTED)

    # ============================================================
    # Raw Document Vault (documents/ + documents/raw/ + l4_documents)
    # ============================================================
    def save_raw_document(self, source_id: str, raw_markdown: str) -> str:
        """Persist clean full-text Markdown to project_dir/documents/ and return relative path."""
        rel_path = f"documents/{source_id}.md"
        full_path = self.project_dir / rel_path
        full_path.write_text(raw_markdown, encoding="utf-8")
        return rel_path

    def save_original_file(self, source_id: str, data: bytes, ext: str = ".pdf") -> Tuple[str, str]:
        """Persist original downloaded PDF/XML/HTML bytes to project_dir/documents/raw/ and return (rel_path, sha256)."""
        clean_ext = ext if ext.startswith(".") else f".{ext}"
        rel_path = f"documents/raw/{source_id}{clean_ext}"
        full_path = self.project_dir / rel_path
        full_path.write_bytes(data)
        digest = f"sha256:{hashlib.sha256(data).hexdigest()}"
        return rel_path, digest

    def read_raw_document(self, ctx: CallerContext, source_id: str) -> Optional[str]:
        self._assert_read(ctx)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT full_markdown FROM l4_documents WHERE source_id = ?", (source_id,)
            ).fetchone()
            if row is not None and row["full_markdown"]:
                return str(row["full_markdown"])
        path = self.documents_dir / f"{source_id}.md"
        if not path.is_file():
            return None
        return path.read_text(encoding="utf-8", errors="ignore")

    def get_document_archive(self, ctx: CallerContext, source_id: str) -> Optional[Dict[str, Any]]:
        """Return full-text Markdown and archived original file metadata (PDF/XML/HTML) from SQLite."""
        self._assert_read(ctx)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT source_id, full_markdown, original_file_path, original_mime,
                       original_sha256, fulltext_origin, byte_size, updated_at
                FROM l4_documents WHERE source_id = ?
                """,
                (source_id,),
            ).fetchone()
        if row is None:
            return None
        orig_rel = row["original_file_path"]
        return {
            "source_id": row["source_id"],
            "full_markdown": row["full_markdown"],
            "original_file_path": orig_rel,
            "original_abs_path": str((self.project_dir / orig_rel).resolve()) if orig_rel else None,
            "original_mime": row["original_mime"] or "",
            "original_sha256": row["original_sha256"] or "",
            "fulltext_origin": row["fulltext_origin"] or "",
            "byte_size": int(row["byte_size"] or 0),
            "updated_at": row["updated_at"],
        }

    # ============================================================
    # Sources, Chunks & Claims Ingestion
    # ============================================================
    def ingest_source_bundle(
        self,
        ctx: CallerContext,
        source: InfoSource,
        chunks: Sequence[DocumentChunk] = (),
        raw_markdown: Optional[str] = None,
        current_year: Optional[int] = None,
        original_bytes: Optional[bytes] = None,
        original_ext: str = "",
        original_mime: str = "",
        fulltext_origin: str = "",
    ) -> InfoSource:
        """Atomically ingest a Q-LLM-quarantined InfoSource, DocumentChunks, AtomicClaims & full-text archive."""
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T3_COLD_POOL, ActionKind.WRITE_QUARANTINED)
        CaMeLGuard.assert_quarantined_provenance(source.quarantine_verified)

        now_year = current_year or datetime.now(timezone.utc).year
        quality_w, depth_w, gamma, ess = compute_universal_literature_ess(
            source_tier=source.source_tier,
            study_design=source.study_design,
            reading_depth=source.reading_depth,
            pub_year=source.pub_year,
            current_year=now_year,
            sample_size=source.sample_size,
            domain_match=source.domain_match,
            ess_max_single=self.ess_max_single,
        )

        raw_doc_path = source.raw_doc_path
        if raw_markdown:
            raw_doc_path = self.save_raw_document(source.source_id, raw_markdown)

        orig_rel_path = source.original_file_path
        orig_sha256 = ""
        orig_size = len(raw_markdown.encode("utf-8")) if raw_markdown else 0
        if original_bytes and original_ext:
            orig_rel_path, orig_sha256 = self.save_original_file(source.source_id, original_bytes, ext=original_ext)
            orig_size = len(original_bytes)

        eff_origin = fulltext_origin or source.fulltext_origin

        normalized_chunks = [
            c.model_copy(
                update={
                    "source_id": source.source_id,
                    "content_hash": c.content_hash or canonical_hash(c.text),
                }
            )
            for c in chunks
        ]
        valid_chunk_ids = {c.chunk_id for c in normalized_chunks}
        fallback_chunk_id = normalized_chunks[0].chunk_id if normalized_chunks else ""

        normalized_claims: List[AtomicClaim] = []
        for clm in source.claims:
            cid = clm.chunk_id if clm.chunk_id in valid_chunk_ids else fallback_chunk_id
            entities = clm.extracted_entities or [x for x in (clm.subject, clm.obj) if x]
            normalized_claims.append(
                clm.model_copy(
                    update={
                        "source_id": source.source_id,
                        "chunk_id": cid,
                        "extracted_entities": list(dict.fromkeys(e.strip() for e in entities if e.strip())),
                    }
                )
            )

        enriched = source.model_copy(
            update={
                "raw_doc_path": raw_doc_path,
                "original_file_path": orig_rel_path,
                "fulltext_origin": eff_origin,
                "quality_weight": round(quality_w, 6),
                "depth_weight": round(depth_w, 6),
                "gamma_discount": round(gamma, 6),
                "ess_single": round(ess, 6),
                "claims": normalized_claims,
            }
        )

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO l4_sources (
                    source_id, doi, arxiv_id, pmcid, pub_year,
                    source_tier, study_design, reading_depth, ess_single,
                    verification_status, raw_doc_path, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    enriched.source_id,
                    enriched.doi,
                    enriched.arxiv_id,
                    enriched.pmcid,
                    enriched.pub_year,
                    enriched.source_tier.value,
                    enriched.study_design.value,
                    enriched.reading_depth.value,
                    enriched.ess_single,
                    enriched.verification_status.value,
                    enriched.raw_doc_path,
                    enriched.model_dump_json(),
                ),
            )
            if raw_markdown or orig_rel_path:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO l4_documents (
                        source_id, full_markdown, original_file_path, original_mime,
                        original_sha256, fulltext_origin, byte_size, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        enriched.source_id,
                        raw_markdown or "",
                        orig_rel_path,
                        original_mime,
                        orig_sha256,
                        eff_origin,
                        orig_size,
                        _utc_now(),
                    ),
                )
            if normalized_chunks:
                conn.execute("DELETE FROM l4_chunks WHERE source_id = ?", (enriched.source_id,))
                for ch in normalized_chunks:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO l4_chunks (
                            chunk_id, source_id, section_role, heading_path,
                            order_index, token_estimate, content_hash, text, payload_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            ch.chunk_id,
                            ch.source_id,
                            ch.section_role.value,
                            ch.heading_path,
                            ch.order_index,
                            ch.token_estimate,
                            ch.content_hash,
                            ch.text,
                            ch.model_dump_json(),
                        ),
                    )
            conn.execute("DELETE FROM l4_claims WHERE source_id = ?", (enriched.source_id,))
            for clm in normalized_claims:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO l4_claims (
                        claim_id, source_id, chunk_id, claim_type, effect_direction, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clm.claim_id,
                        clm.source_id,
                        clm.chunk_id,
                        clm.claim_type.value,
                        clm.effect_direction.value,
                        clm.model_dump_json(),
                    ),
                )
            for ref_key in enriched.references_ids:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO l4_citation_edges (
                        citing_source_id, cited_key, cited_source_id, direction
                    ) VALUES (?, ?, ?, 'backward')
                    """,
                    (enriched.source_id, ref_key, None),
                )
            self._resolve_internal_citation_links(conn)

        self.ledger.append(
            "L4",
            ctx.role.value,
            "INGEST_L4_SOURCE_BUNDLE",
            {
                "source_id": enriched.source_id,
                "title": enriched.title,
                "source_tier": enriched.source_tier.value,
                "study_design": enriched.study_design.value,
                "reading_depth": enriched.reading_depth.value,
                "ess_single": enriched.ess_single,
                "chunk_count": len(normalized_chunks),
                "claim_count": len(normalized_claims),
                "content_hash": canonical_hash(enriched.model_dump(mode="json")),
            },
        )
        return enriched

    @staticmethod
    def _resolve_internal_citation_links(conn: sqlite3.Connection) -> None:
        """Link l4_citation_edges.cited_source_id whenever a cited DOI/arXiv/URL exists in l4_sources."""
        rows = conn.execute("SELECT source_id, doi, arxiv_id, payload_json FROM l4_sources").fetchall()
        key_to_sid: Dict[str, str] = {}
        for r in rows:
            sid = r["source_id"]
            if r["doi"]:
                key_to_sid[r["doi"].lower()] = sid
                key_to_sid[f"https://doi.org/{r['doi'].lower()}"] = sid
            if r["arxiv_id"]:
                key_to_sid[r["arxiv_id"].lower()] = sid
            payload = json.loads(r["payload_json"])
            if payload.get("url"):
                key_to_sid[str(payload["url"]).lower()] = sid
                key_to_sid[str(payload["url"]).rsplit("/", 1)[-1].lower()] = sid
            key_to_sid[sid.lower()] = sid

        edge_rows = conn.execute(
            "SELECT citing_source_id, cited_key FROM l4_citation_edges WHERE cited_source_id IS NULL"
        ).fetchall()
        for er in edge_rows:
            ck = str(er["cited_key"]).strip().lower()
            matched = key_to_sid.get(ck) or key_to_sid.get(ck.rsplit("/", 1)[-1])
            if matched and matched != er["citing_source_id"]:
                conn.execute(
                    "UPDATE l4_citation_edges SET cited_source_id = ? WHERE citing_source_id = ? AND cited_key = ?",
                    (matched, er["citing_source_id"], er["cited_key"]),
                )

    def tag_source(self, ctx: CallerContext, source_id: str, tag: str) -> InfoSource:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T3_COLD_POOL, ActionKind.WRITE_QUARANTINED)
        with self._connect() as conn:
            row = conn.execute("SELECT payload_json FROM l4_sources WHERE source_id = ?", (source_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown L4 source_id: {source_id}")
            src = InfoSource.model_validate_json(row["payload_json"])
            updated = src.model_copy(update={"tags": sorted(set([*src.tags, tag]))})
            conn.execute(
                "UPDATE l4_sources SET payload_json = ? WHERE source_id = ?",
                (updated.model_dump_json(), source_id),
            )
        self.ledger.append("L4", ctx.role.value, "TAG_L4_SOURCE", {"source_id": source_id, "tag": tag})
        return updated

    def get_source(self, ctx: CallerContext, source_id: str) -> Optional[InfoSource]:
        self._assert_read(ctx)
        with self._connect() as conn:
            row = conn.execute("SELECT payload_json FROM l4_sources WHERE source_id = ?", (source_id,)).fetchone()
        return InfoSource.model_validate_json(row["payload_json"]) if row else None

    def list_sources(self, ctx: CallerContext, include_banned: bool = False) -> List[InfoSource]:
        self._assert_read(ctx)
        with self._connect() as conn:
            rows = conn.execute("SELECT payload_json FROM l4_sources ORDER BY rowid ASC").fetchall()
        sources = [InfoSource.model_validate_json(r["payload_json"]) for r in rows]
        if not include_banned:
            sources = [s for s in sources if BANNED_TAG not in s.tags]
        return sources

    def get_chunk(self, ctx: CallerContext, chunk_id: str) -> Optional[DocumentChunk]:
        self._assert_read(ctx)
        with self._connect() as conn:
            row = conn.execute("SELECT payload_json FROM l4_chunks WHERE chunk_id = ?", (chunk_id,)).fetchone()
        return DocumentChunk.model_validate_json(row["payload_json"]) if row else None

    def list_chunks(
        self,
        ctx: CallerContext,
        source_id: Optional[str] = None,
        section_roles: Optional[Sequence[SectionRole]] = None,
        include_banned: bool = False,
    ) -> List[DocumentChunk]:
        self._assert_read(ctx)
        banned_ids = set()
        if not include_banned:
            banned_ids = {s.source_id for s in self.list_sources(ctx, include_banned=True) if BANNED_TAG in s.tags}
        sql = "SELECT source_id, payload_json FROM l4_chunks WHERE 1=1"
        params: List[Any] = []
        if source_id is not None:
            sql += " AND source_id = ?"
            params.append(source_id)
        if section_roles:
            placeholders = ",".join("?" for _ in section_roles)
            sql += f" AND section_role IN ({placeholders})"
            params.extend(r.value for r in section_roles)
        sql += " ORDER BY source_id ASC, order_index ASC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            DocumentChunk.model_validate_json(r["payload_json"])
            for r in rows
            if r["source_id"] not in banned_ids
        ]

    def list_claims(
        self,
        ctx: CallerContext,
        source_id: Optional[str] = None,
        claim_types: Optional[Sequence[ClaimType]] = None,
        include_banned: bool = False,
    ) -> List[AtomicClaim]:
        self._assert_read(ctx)
        banned_ids = set()
        if not include_banned:
            banned_ids = {s.source_id for s in self.list_sources(ctx, include_banned=True) if BANNED_TAG in s.tags}
        sql = "SELECT source_id, payload_json FROM l4_claims WHERE 1=1"
        params: List[Any] = []
        if source_id is not None:
            sql += " AND source_id = ?"
            params.append(source_id)
        if claim_types:
            placeholders = ",".join("?" for _ in claim_types)
            sql += f" AND claim_type IN ({placeholders})"
            params.extend(ct.value for ct in claim_types)
        sql += " ORDER BY rowid ASC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            AtomicClaim.model_validate_json(r["payload_json"])
            for r in rows
            if r["source_id"] not in banned_ids
        ]

    def get_citation_neighborhood(self, ctx: CallerContext, source_id: str) -> CitationNeighborhood:
        self._assert_read(ctx)
        with self._connect() as conn:
            out_rows = conn.execute(
                "SELECT citing_source_id, cited_key, cited_source_id, direction FROM l4_citation_edges WHERE citing_source_id = ?",
                (source_id,),
            ).fetchall()
            in_rows = conn.execute(
                "SELECT citing_source_id, cited_key, cited_source_id, direction FROM l4_citation_edges WHERE cited_source_id = ?",
                (source_id,),
            ).fetchall()
        return CitationNeighborhood(
            source_id=source_id,
            references=[CitationEdge(**dict(r)) for r in out_rows],
            cited_by=[CitationEdge(**dict(r)) for r in in_rows],
        )

    def list_internal_citation_pairs(self, ctx: CallerContext) -> List[Tuple[str, str]]:
        self._assert_read(ctx)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT citing_source_id, cited_source_id FROM l4_citation_edges WHERE cited_source_id IS NOT NULL"
            ).fetchall()
        return [(str(r["citing_source_id"]), str(r["cited_source_id"])) for r in rows]

    def compute_capped_ess(self, ctx: CallerContext, source_ids: Sequence[str]) -> float:
        sources = {s.source_id: s for s in self.list_sources(ctx, include_banned=False)}
        ess_vals = [sources[sid].ess_single for sid in source_ids if sid in sources]
        return cap_total_literature_ess(ess_vals, ess_max_total=self.ess_max_total)

    # ============================================================
    # Embedding Blob Persistence (Chunks & Claims)
    # ============================================================
    def save_chunk_embeddings(self, pairs: Sequence[Tuple[str, np.ndarray]]) -> None:
        if not pairs:
            return
        with self._connect() as conn:
            conn.executemany(
                "UPDATE l4_chunks SET embedding_blob = ? WHERE chunk_id = ?",
                [(encode_embedding(vec), cid) for cid, vec in pairs],
            )

    def load_chunk_embeddings(self, chunk_ids: Sequence[str]) -> Dict[str, np.ndarray]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT chunk_id, embedding_blob FROM l4_chunks WHERE chunk_id IN ({placeholders})",
                list(chunk_ids),
            ).fetchall()
        out: Dict[str, np.ndarray] = {}
        for r in rows:
            vec = decode_embedding(r["embedding_blob"])
            if vec is not None:
                out[str(r["chunk_id"])] = vec
        return out

    def save_claim_embeddings(self, pairs: Sequence[Tuple[str, np.ndarray]]) -> None:
        if not pairs:
            return
        with self._connect() as conn:
            conn.executemany(
                "UPDATE l4_claims SET embedding_blob = ? WHERE claim_id = ?",
                [(encode_embedding(vec), cid) for cid, vec in pairs],
            )

    def load_claim_embeddings(self, claim_ids: Sequence[str]) -> Dict[str, np.ndarray]:
        if not claim_ids:
            return {}
        placeholders = ",".join("?" for _ in claim_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT claim_id, embedding_blob FROM l4_claims WHERE claim_id IN ({placeholders})",
                list(claim_ids),
            ).fetchall()
        out: Dict[str, np.ndarray] = {}
        for r in rows:
            vec = decode_embedding(r["embedding_blob"])
            if vec is not None:
                out[str(r["claim_id"])] = vec
        return out

    # ============================================================
    # Public Datasets
    # ============================================================
    def ingest_public_dataset(self, ctx: CallerContext, dataset: PublicDatasetRecord) -> PublicDatasetRecord:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T3_COLD_POOL, ActionKind.WRITE_QUARANTINED)
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO l4_public_datasets (dataset_id, source_id, payload_json) VALUES (?, ?, ?)",
                (dataset.dataset_id, dataset.source_id, dataset.model_dump_json()),
            )
        self.ledger.append("L4", ctx.role.value, "INGEST_L4_PUBLIC_DATASET", dataset.model_dump(mode="json"))
        return dataset

    def list_public_datasets(self, ctx: CallerContext) -> List[PublicDatasetRecord]:
        self._assert_read(ctx)
        with self._connect() as conn:
            rows = conn.execute("SELECT payload_json FROM l4_public_datasets ORDER BY rowid ASC").fetchall()
        return [PublicDatasetRecord.model_validate_json(r["payload_json"]) for r in rows]

    # ============================================================
    # RAPTOR Topic Tree Persistence
    # ============================================================
    def save_topic_tree(
        self,
        ctx: CallerContext,
        nodes: Sequence[TopicTreeNode],
        embeddings: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T3_COLD_POOL, ActionKind.WRITE_QUARANTINED)
        with self._connect() as conn:
            conn.execute("DELETE FROM l4_topic_nodes")
            for n in nodes:
                blob = encode_embedding(embeddings[n.node_id]) if embeddings and n.node_id in embeddings else None
                conn.execute(
                    """
                    INSERT OR REPLACE INTO l4_topic_nodes (
                        node_id, level, parent_id, facet_id, title, payload_json, embedding_blob
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (n.node_id, n.level, n.parent_id, n.facet_id, n.title, n.model_dump_json(), blob),
                )
        self.ledger.append(
            "L4",
            ctx.role.value,
            "BUILD_L4_TOPIC_TREE",
            {"node_count": len(nodes), "levels": sorted({n.level for n in nodes})},
        )

    def list_topic_nodes(self, ctx: CallerContext, level: Optional[int] = None) -> List[TopicTreeNode]:
        self._assert_read(ctx)
        with self._connect() as conn:
            if level is not None:
                rows = conn.execute(
                    "SELECT payload_json FROM l4_topic_nodes WHERE level = ? ORDER BY rowid ASC", (level,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT payload_json FROM l4_topic_nodes ORDER BY level DESC, rowid ASC").fetchall()
        return [TopicTreeNode.model_validate_json(r["payload_json"]) for r in rows]

    # ============================================================
    # Deep Research Session & Round Checkpoints
    # ============================================================
    def save_session_memory(self, ctx: CallerContext, memory: ResearchWorkingMemory, status: str = "running") -> None:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T3_COLD_POOL, ActionKind.WRITE_QUARANTINED)
        now = _utc_now()
        updated = memory.model_copy(update={"updated_at": now})
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT created_at FROM l4_research_sessions WHERE session_id = ?", (updated.session_id,)
            ).fetchone()
            created_at = str(existing["created_at"]) if existing else now
            conn.execute(
                """
                INSERT OR REPLACE INTO l4_research_sessions (
                    session_id, research_topic, status, latest_round, memory_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    updated.session_id,
                    updated.research_topic,
                    status,
                    updated.round_num,
                    updated.model_dump_json(),
                    created_at,
                    now,
                ),
            )

    def load_latest_session(self) -> Optional[Tuple[str, ResearchWorkingMemory]]:
        """Read back the most recent research session as (status, memory).

        Used to recover UI state after a server restart clears the in-memory job registry.
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT status, memory_json FROM l4_research_sessions ORDER BY updated_at DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        try:
            return str(row["status"]), ResearchWorkingMemory.model_validate_json(str(row["memory_json"]))
        except Exception:
            return None

    def save_round_checkpoint(
        self,
        ctx: CallerContext,
        session_id: str,
        round_num: int,
        plan: ResearchStepPlan,
        memory: ResearchWorkingMemory,
        summary: DeepResearchRoundSummary,
    ) -> None:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T3_COLD_POOL, ActionKind.WRITE_QUARANTINED)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO l4_research_rounds (
                    session_id, round_num, plan_json, memory_json, summary_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    round_num,
                    plan.model_dump_json(),
                    memory.model_dump_json(),
                    summary.model_dump_json(),
                    _utc_now(),
                ),
            )
        self.save_session_memory(ctx, memory, status="running")
        self.ledger.append(
            "L4",
            ctx.role.value,
            "L4_DEEP_RESEARCH_ROUND",
            {
                "session_id": session_id,
                "round_num": round_num,
                "new_sources": summary.new_sources_ingested,
                "new_claims": summary.new_claims_extracted,
                "open_gaps": sum(1 for g in memory.gaps if g.status in ("open", "investigating")),
            },
        )

    def load_working_memory(
        self, ctx: CallerContext, session_id: Optional[str] = None
    ) -> Optional[ResearchWorkingMemory]:
        self._assert_read(ctx)
        with self._connect() as conn:
            if session_id is not None:
                row = conn.execute(
                    "SELECT memory_json FROM l4_research_sessions WHERE session_id = ?", (session_id,)
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT memory_json FROM l4_research_sessions ORDER BY updated_at DESC LIMIT 1"
                ).fetchone()
        return ResearchWorkingMemory.model_validate_json(row["memory_json"]) if row else None

    def list_round_summaries(self, ctx: CallerContext, session_id: str) -> List[DeepResearchRoundSummary]:
        self._assert_read(ctx)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT summary_json FROM l4_research_rounds WHERE session_id = ? ORDER BY round_num ASC",
                (session_id,),
            ).fetchall()
        return [DeepResearchRoundSummary.model_validate_json(r["summary_json"]) for r in rows]
