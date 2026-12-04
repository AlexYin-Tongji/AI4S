"""Direct, lossless local directory ingestion for user-curated literature & datasets.

When a user supplies a local directory (or list of files), everything inside is treated as
explicitly required:
- Every supported literature file (.pdf, .md, .markdown, .txt, .html, .htm) is parsed in full,
  structure-chunked, Q-LLM distilled, and written to L4 SQLite + documents/ without keyword
  filtering, count limits, or relevance rejection.
- Every supported dataset file (.csv, .tsv, .json, .jsonl, .parquet, .xlsx) is mounted into the
  immutable ReadOnlyDataVault (SHA-256 verified), profiled into structured Markdown (schema,
  missing rates, numeric summary stats, sample rows), Q-LLM distilled into L4 claims & chunks,
  and registered in l4_public_datasets so L4/L2/L3/L1 can immediately retrieve and reason over it.
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from uuid import uuid4

from pydantic import BaseModel, Field

from rsi.anchor.data_vault import DataVaultEntry, ReadOnlyDataVault
from rsi.kb.info.chunker import DocumentFetcher, StructureAwareChunker
from rsi.kb.info.distiller import QuarantinedDistiller
from rsi.kb.info.models import (
    AtomicClaim,
    DocumentChunk,
    GapReadingNote,
    InfoSource,
    KnowledgeGap,
    PublicDatasetRecord,
    RawSearchHit,
    TopicLandscapeView,
)
from rsi.kb.info.store import InformationStore
from rsi.kb.info.topic_tree import TopicTreeBuilder
from rsi.llm.gateway import LLMGateway
from rsi.types import (
    CallerContext,
    ReadingDepth,
    SourceTier,
    StudyDesign,
    VerificationStatus,
)

LOCAL_DOCUMENT_EXTENSIONS = frozenset({".pdf", ".md", ".markdown", ".txt", ".html", ".htm"})
LOCAL_DATASET_EXTENSIONS = frozenset({".csv", ".tsv", ".json", ".jsonl", ".parquet", ".xlsx"})


class LocalDirectoryManifest(BaseModel):
    """Scanned inventory of user-supplied local paths split into documents, datasets & skipped."""

    documents: List[Path] = Field(default_factory=list)
    datasets: List[Path] = Field(default_factory=list)
    unsupported: List[Tuple[Path, str]] = Field(default_factory=list)


class IngestedLocalDataset(BaseModel):
    """Summary record for a local dataset mounted in the Vault and indexed into L4."""

    file_path: str
    filename: str
    file_format: str
    vault_dataset_id: Optional[str] = None
    public_dataset_id: str
    source_id: str
    row_count: Optional[int] = None
    columns: List[str] = Field(default_factory=list)
    sha256: str


class LocalIngestReport(BaseModel):
    """Complete result of direct local directory ingestion."""

    scanned_documents: int = 0
    scanned_datasets: int = 0
    ingested_documents: int = 0
    ingested_datasets: int = 0
    skipped_existing: List[str] = Field(default_factory=list)
    unsupported_files: List[str] = Field(default_factory=list)
    failed_files: List[str] = Field(default_factory=list)
    total_chunks_stored: int = 0
    total_claims_extracted: int = 0
    ingested_sources: List[InfoSource] = Field(default_factory=list)
    dataset_records: List[IngestedLocalDataset] = Field(default_factory=list)
    gap_notes: List[GapReadingNote] = Field(default_factory=list)
    landscape: Optional[TopicLandscapeView] = None


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return f"sha256:{h.hexdigest()}"


def _is_hidden_or_cache(path: Path, root: Optional[Path] = None) -> bool:
    rel_parts = path.relative_to(root).parts if root is not None else (path.name,)
    for part in rel_parts:
        if part.startswith(".") or part == "__pycache__":
            return True
    return False


def scan_local_paths(paths: Sequence[Path]) -> LocalDirectoryManifest:
    """Recursively scan user-supplied files/folders and classify documents vs datasets."""
    docs: List[Path] = []
    datasets: List[Path] = []
    unsupported: List[Tuple[Path, str]] = []
    seen: set[Path] = set()

    def _classify(file_path: Path) -> None:
        resolved = file_path.resolve()
        if resolved in seen:
            return
        seen.add(resolved)
        ext = resolved.suffix.lower()
        if ext in LOCAL_DOCUMENT_EXTENSIONS:
            docs.append(resolved)
        elif ext in LOCAL_DATASET_EXTENSIONS:
            datasets.append(resolved)
        else:
            unsupported.append((resolved, f"Unsupported extension '{ext or '(none)'}'"))

    for raw in paths:
        p = Path(raw)
        if not p.exists():
            unsupported.append((p, "Path does not exist"))
            continue
        if p.is_file():
            _classify(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if not child.is_file() or _is_hidden_or_cache(child, root=p):
                    continue
                _classify(child)

    return LocalDirectoryManifest(documents=docs, datasets=datasets, unsupported=unsupported)


def _try_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    s = str(value).strip()
    if not s:
        return None
    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def _summarize_rows(
    columns: Sequence[str],
    rows: Sequence[Dict[str, Any]],
    max_sample_rows: int = 8,
) -> Tuple[List[str], List[str]]:
    """Build Markdown schema/statistics table lines and sample-row table lines."""
    total = len(rows)
    stat_lines: List[str] = [
        "| Column | Missing Rate | Numeric Count | Min | Mean | Max | Example Values |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for col in columns[:40]:
        missing = 0
        nums: List[float] = []
        examples: List[str] = []
        for r in rows:
            val = r.get(col)
            if val is None or str(val).strip() == "":
                missing += 1
                continue
            s_val = str(val).strip().replace("|", "/").replace("\n", " ")[:48]
            if s_val and s_val not in examples and len(examples) < 3:
                examples.append(s_val)
            fv = _try_float(val)
            if fv is not None:
                nums.append(fv)
        miss_rate = f"{(missing / total):.1%}" if total > 0 else "0.0%"
        if nums:
            mn = f"{min(nums):.4g}"
            av = f"{(sum(nums) / len(nums)):.4g}"
            mx = f"{max(nums):.4g}"
        else:
            mn = av = mx = "-"
        ex_str = ", ".join(examples) if examples else "-"
        stat_lines.append(f"| {col} | {miss_rate} | {len(nums)} | {mn} | {av} | {mx} | {ex_str} |")

    sample_lines: List[str] = []
    if columns and rows:
        vis_cols = list(columns[:16])
        sample_lines.append("| " + " | ".join(vis_cols) + " |")
        sample_lines.append("| " + " | ".join("---" for _ in vis_cols) + " |")
        for r in rows[:max_sample_rows]:
            cells = [
                str(r.get(c, "")).strip().replace("|", "/").replace("\n", " ")[:40]
                for c in vis_cols
            ]
            sample_lines.append("| " + " | ".join(cells) + " |")
    return stat_lines, sample_lines


def build_dataset_profile_markdown(
    path: Path,
    entry: Optional[DataVaultEntry] = None,
    max_sample_rows: int = 8,
    max_scan_rows: int = 5000,
) -> Tuple[str, Optional[int], List[str]]:
    """Profile a local dataset file into clean section-structured Markdown for Q-LLM ingestion."""
    ext = path.suffix.lower()
    row_count: Optional[int] = entry.row_count if entry is not None else None
    columns: List[str] = list(entry.columns) if entry is not None else []
    rows_for_stats: List[Dict[str, Any]] = []
    json_preview: Optional[str] = None

    try:
        if ext in (".csv", ".tsv"):
            delim = "\t" if ext == ".tsv" else ","
            with path.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f, delimiter=delim)
                columns = [c for c in (reader.fieldnames or []) if c is not None]
                total = 0
                for row in reader:
                    total += 1
                    if len(rows_for_stats) < max_scan_rows:
                        rows_for_stats.append(dict(row))
                row_count = total
        elif ext == ".jsonl":
            col_set: set[str] = set()
            cols_order: List[str] = []
            total = 0
            with path.open("r", encoding="utf-8-sig") as f:
                for line in f:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    item = json.loads(stripped)
                    total += 1
                    if isinstance(item, dict):
                        for k in item.keys():
                            ks = str(k)
                            if ks not in col_set:
                                col_set.add(ks)
                                cols_order.append(ks)
                        if len(rows_for_stats) < max_scan_rows:
                            rows_for_stats.append({str(k): v for k, v in item.items()})
            columns = cols_order or columns
            row_count = total
        elif ext == ".json":
            parsed = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(parsed, list):
                row_count = len(parsed)
                if parsed and isinstance(parsed[0], dict):
                    col_set = set()
                    cols_order = []
                    for item in parsed[:max_scan_rows]:
                        if isinstance(item, dict):
                            for k in item.keys():
                                ks = str(k)
                                if ks not in col_set:
                                    col_set.add(ks)
                                    cols_order.append(ks)
                            rows_for_stats.append({str(k): v for k, v in item.items()})
                    columns = cols_order or columns
                else:
                    json_preview = json.dumps(parsed[:max_sample_rows], ensure_ascii=False, indent=2)[:4000]
            elif isinstance(parsed, dict):
                columns = [str(k) for k in parsed.keys()]
                list_vals = {k: v for k, v in parsed.items() if isinstance(v, list)}
                if list_vals and len(set(len(v) for v in list_vals.values())) == 1:
                    n = len(next(iter(list_vals.values())))
                    row_count = n
                    for i in range(min(n, max_scan_rows)):
                        rows_for_stats.append({str(k): list_vals[k][i] for k in list_vals})
                else:
                    json_preview = json.dumps(parsed, ensure_ascii=False, indent=2)[:4000]
    except Exception:
        pass

    pretty_name = path.stem.replace("_", " ").replace("-", " ").strip() or path.name
    vault_line = f"- Vault Dataset ID: `{entry.dataset_id}` (`{entry.sha256}`)\n" if entry else ""
    size_bytes = entry.size_bytes if entry else path.stat().st_size

    parts: List[str] = [
        f"# Abstract\n\n"
        f"Local empirical dataset `{path.name}` ({pretty_name}), format `{ext.lstrip('.')}`, "
        f"size {size_bytes} bytes.\n"
        f"{vault_line}"
        f"- Row count: {row_count if row_count is not None else 'unknown'}\n"
        f"- Variables / columns ({len(columns)}): {', '.join(columns[:30]) if columns else 'unparsed binary/nested format'}",
    ]

    if columns and rows_for_stats:
        stat_lines, sample_lines = _summarize_rows(columns, rows_for_stats, max_sample_rows=max_sample_rows)
        parts.append("# Experimental Setup\n\n## Schema and Summary Statistics\n\n" + "\n".join(stat_lines))
        if sample_lines:
            parts.append("# Results\n\n## Sample Observations\n\n" + "\n".join(sample_lines))
    elif json_preview:
        parts.append(f"# Results\n\n## JSON Data Preview\n\n```json\n{json_preview}\n```")
    else:
        parts.append(
            "# Experimental Setup\n\n"
            f"Binary/tabular dataset stored immutably in vault (`{path.name}`, format `{ext.lstrip('.')}`). "
            "Use the Vault Dataset ID to load the full file programmatically for statistical analysis."
        )

    return "\n\n".join(parts), row_count, columns


class LocalDirectoryIngestor:
    """Losslessly ingests every document and dataset from user-supplied local paths into L4 & Vault."""

    def __init__(
        self,
        store: InformationStore,
        llm: LLMGateway,
        vault: Optional[ReadOnlyDataVault] = None,
        fetcher: Optional[DocumentFetcher] = None,
        chunker: Optional[StructureAwareChunker] = None,
        distiller: Optional[QuarantinedDistiller] = None,
        topic_tree_builder: Optional[TopicTreeBuilder] = None,
    ) -> None:
        self.store = store
        self.llm = llm
        self.vault = vault
        self.fetcher = fetcher or DocumentFetcher(online=False)
        self.chunker = chunker or StructureAwareChunker()
        self.distiller = distiller or QuarantinedDistiller(llm=llm)
        self.topic_tree_builder = topic_tree_builder

    def _existing_sha_index(self, ctx: CallerContext) -> Dict[str, InfoSource]:
        by_sha: Dict[str, InfoSource] = {}
        for src in self.store.list_sources(ctx, include_banned=True):
            for tag in src.tags:
                if tag.startswith("local_sha256:"):
                    by_sha[tag.removeprefix("local_sha256:")] = src
        return by_sha

    async def _ingest_document(
        self,
        ctx: CallerContext,
        doc_path: Path,
        file_sha: str,
        topic: str,
        active_gaps: Sequence[KnowledgeGap],
        current_year: int,
    ) -> Tuple[InfoSource, List[DocumentChunk], List[GapReadingNote]]:
        pretty_title = doc_path.stem.replace("_", " ").replace("-", " ").strip() or doc_path.name
        hit = RawSearchHit(
            provider="local_corpus",
            title=pretty_title,
            pub_year=current_year,
            venue="Local Document",
            local_path=str(doc_path),
            raw_text=f"Local user-curated document: {doc_path.name}",
            search_round=0,
        )
        source_id = f"src_{uuid4().hex[:10]}"
        fetched = await self.fetcher.fetch(hit, fetch_full_text=True)
        chunks = self.chunker.chunk(source_id=source_id, markdown_text=fetched.raw_markdown)

        distill_env, gap_notes = await self.distiller.distill_chunks(
            hit=hit,
            chunks=chunks,
            topic=topic or f"User-curated local corpus ({pretty_title})",
            active_gaps=active_gaps,
            reading_depth=fetched.reading_depth,
        )
        bundle = distill_env.data
        # User guarantees all local files are needed -> never drop on relevance/domain_match
        domain_match = max(0.85, float(bundle.domain_match))
        tags = [
            "LOCAL_DOCUMENT",
            "provider:local_corpus",
            f"depth:{fetched.reading_depth.value}",
            f"tier:{SourceTier.PEER_REVIEWED.value}",
            f"design:{bundle.study_design.value}",
            f"local_file:{doc_path.name}",
            f"local_sha256:{file_sha}",
        ]
        claims = [
            AtomicClaim(
                source_id=source_id,
                chunk_id=c.chunk_id,
                section_role=c.section_role,
                claim_type=c.claim_type,
                subject=c.subject,
                predicate=c.predicate,
                obj=c.obj,
                statement=c.statement or f"{c.subject} {c.predicate} {c.obj}",
                effect_direction=c.effect_direction,
                verbatim_quote=c.verbatim_quote,
                evidence_loc=c.evidence_loc,
                quantitative_value=c.quantitative_value,
                quantitative_unit=c.quantitative_unit,
                quantitative_summary=c.quantitative_summary,
                regime_conditions=c.regime_conditions,
                extracted_entities=c.extracted_entities,
                confidence=c.confidence,
            )
            for c in bundle.claims
        ]
        src = InfoSource(
            source_id=source_id,
            title=bundle.title.strip() if bundle.title and len(bundle.title.strip()) >= 4 else pretty_title,
            authors=[],
            pub_year=bundle.pub_year or current_year,
            venue=bundle.venue or "Local Document",
            sample_size=max(0, bundle.sample_size),
            source_tier=SourceTier.PEER_REVIEWED,
            study_design=bundle.study_design,
            reading_depth=fetched.reading_depth,
            domain_match=domain_match,
            verification_status=VerificationStatus.FORMAT_VALID_UNCHECKED,
            verification_reason=f"User-curated local document ({doc_path.name})",
            abstract_summary=bundle.abstract_summary,
            problem_summary=bundle.problem_summary,
            method_summary=bundle.method_summary,
            key_results_summary=bundle.key_results_summary,
            assumptions=bundle.assumptions,
            limitations=bundle.limitations,
            quarantine_verified=distill_env.quarantine_verified,
            tags=tags,
            claims=claims,
        )
        ingested = self.store.ingest_source_bundle(
            ctx=ctx,
            source=src,
            chunks=chunks,
            raw_markdown=fetched.raw_markdown,
            current_year=current_year,
            original_bytes=fetched.original_bytes,
            original_ext=fetched.original_ext,
            original_mime=fetched.original_mime,
            fulltext_origin=fetched.origin,
        )

        # Register any external dataset explicitly referenced inside this local document
        if bundle.is_public_dataset and bundle.dataset_name:
            source_urls = {
                m.rstrip(".,;:!?。；，")
                for m in re.findall(r'https?://[^\s<>"\]\)]+', fetched.raw_markdown)
            }
            ds_url = bundle.dataset_url if bundle.dataset_url in source_urls else None
            self.store.ingest_public_dataset(
                ctx,
                PublicDatasetRecord(
                    name=bundle.dataset_name.strip(),
                    url=ds_url,
                    access_mode="source_link_unverified" if ds_url else "metadata_only",
                    description=bundle.dataset_description or bundle.abstract_summary or ingested.title,
                    sample_size=bundle.sample_size if bundle.sample_size > 0 else None,
                    variables=bundle.dataset_variables,
                    source_id=ingested.source_id,
                ),
            )

        tagged_notes = [gn.model_copy(update={"source_id": ingested.source_id}) for gn in gap_notes]
        return ingested, chunks, tagged_notes

    async def _ingest_dataset(
        self,
        ctx: CallerContext,
        data_path: Path,
        file_sha: str,
        topic: str,
        active_gaps: Sequence[KnowledgeGap],
        current_year: int,
    ) -> Tuple[InfoSource, List[DocumentChunk], List[GapReadingNote], IngestedLocalDataset]:
        pretty_name = data_path.stem.replace("_", " ").replace("-", " ").strip() or data_path.name
        vault_entry: Optional[DataVaultEntry] = None
        if self.vault is not None:
            vault_entry = self.vault.mount_file(
                ctx=ctx,
                source_path=data_path,
                description=f"User-curated local dataset ({data_path.name})"
                + (f" for topic: {topic}" if topic else ""),
                deduplicate_by_sha256=True,
            )

        profile_md, row_count, columns = build_dataset_profile_markdown(data_path, entry=vault_entry)
        source_id = f"src_{uuid4().hex[:10]}"
        chunks = self.chunker.chunk(source_id=source_id, markdown_text=profile_md)

        hit = RawSearchHit(
            provider="local_dataset",
            title=f"Dataset: {pretty_name}",
            pub_year=current_year,
            venue="Local Data Vault" if vault_entry else "Local Dataset",
            local_path=str(data_path),
            raw_text=profile_md[:2400],
            is_dataset_candidate=True,
            search_round=0,
        )
        distill_env, gap_notes = await self.distiller.distill_chunks(
            hit=hit,
            chunks=chunks,
            topic=topic or f"User-curated local dataset ({pretty_name})",
            active_gaps=active_gaps,
            reading_depth=ReadingDepth.FULL_TEXT_CHUNKED,
        )
        bundle = distill_env.data
        domain_match = max(0.90, float(bundle.domain_match))
        effective_rows = row_count if row_count is not None else (bundle.sample_size or 0)
        effective_vars = list(dict.fromkeys([*columns, *bundle.dataset_variables]))

        tags = [
            "LOCAL_DATASET",
            "provider:local_dataset",
            f"depth:{ReadingDepth.FULL_TEXT_CHUNKED.value}",
            f"tier:{SourceTier.PEER_REVIEWED.value}",
            f"design:{StudyDesign.OBSERVATIONAL_EMPIRICAL.value}",
            f"local_file:{data_path.name}",
            f"local_sha256:{file_sha}",
        ]
        if vault_entry is not None:
            tags.append(f"vault:{vault_entry.dataset_id}")

        claims = [
            AtomicClaim(
                source_id=source_id,
                chunk_id=c.chunk_id,
                section_role=c.section_role,
                claim_type=c.claim_type,
                subject=c.subject,
                predicate=c.predicate,
                obj=c.obj,
                statement=c.statement or f"{c.subject} {c.predicate} {c.obj}",
                effect_direction=c.effect_direction,
                verbatim_quote=c.verbatim_quote,
                evidence_loc=c.evidence_loc or f"{data_path.name}",
                quantitative_value=c.quantitative_value,
                quantitative_unit=c.quantitative_unit,
                quantitative_summary=c.quantitative_summary,
                regime_conditions=c.regime_conditions,
                extracted_entities=c.extracted_entities or effective_vars[:8],
                confidence=c.confidence,
            )
            for c in bundle.claims
        ]

        summary_desc = (
            bundle.dataset_description
            or bundle.abstract_summary
            or f"Local dataset {data_path.name} ({effective_rows} rows, columns: {', '.join(effective_vars[:12])})"
        )
        src = InfoSource(
            source_id=source_id,
            title=bundle.dataset_name.strip() if bundle.dataset_name else f"Dataset: {pretty_name}",
            authors=[],
            pub_year=current_year,
            venue="Local Data Vault" if vault_entry else "Local Dataset",
            url=vault_entry.stored_path if vault_entry else str(data_path),
            sample_size=max(0, effective_rows),
            source_tier=SourceTier.PEER_REVIEWED,
            study_design=StudyDesign.OBSERVATIONAL_EMPIRICAL,
            reading_depth=ReadingDepth.FULL_TEXT_CHUNKED,
            domain_match=domain_match,
            verification_status=VerificationStatus.VERIFIED,
            verification_reason=f"User-curated local dataset mounted ({data_path.name})",
            abstract_summary=summary_desc,
            problem_summary=bundle.problem_summary,
            method_summary=bundle.method_summary or f"Tabular/structured empirical dataset ({data_path.suffix.lstrip('.')})",
            key_results_summary=bundle.key_results_summary,
            assumptions=bundle.assumptions,
            limitations=bundle.limitations,
            quarantine_verified=distill_env.quarantine_verified,
            tags=tags,
            claims=claims,
        )
        ingested = self.store.ingest_source_bundle(
            ctx=ctx,
            source=src,
            chunks=chunks,
            raw_markdown=profile_md,
            current_year=current_year,
        )

        pub_ds = PublicDatasetRecord(
            dataset_id=vault_entry.dataset_id if vault_entry else f"localds_{uuid4().hex[:8]}",
            name=bundle.dataset_name.strip() if bundle.dataset_name else pretty_name,
            url=vault_entry.stored_path if vault_entry else str(data_path),
            description=summary_desc,
            sample_size=effective_rows if effective_rows > 0 else None,
            variables=effective_vars,
            license="user_local",
            access_mode="local_vault" if vault_entry else "local_file",
            source_id=ingested.source_id,
        )
        self.store.ingest_public_dataset(ctx, pub_ds)

        ds_summary = IngestedLocalDataset(
            file_path=str(data_path),
            filename=data_path.name,
            file_format=data_path.suffix.lstrip(".").lower(),
            vault_dataset_id=vault_entry.dataset_id if vault_entry else None,
            public_dataset_id=pub_ds.dataset_id,
            source_id=ingested.source_id,
            row_count=row_count,
            columns=effective_vars,
            sha256=vault_entry.sha256 if vault_entry else file_sha,
        )
        tagged_notes = [gn.model_copy(update={"source_id": ingested.source_id}) for gn in gap_notes]
        return ingested, chunks, tagged_notes, ds_summary

    async def ingest(
        self,
        ctx: CallerContext,
        paths: Sequence[Path],
        topic: str = "",
        active_gaps: Sequence[KnowledgeGap] = (),
        current_year: Optional[int] = None,
        rebuild_topic_tree: bool = True,
        concurrency: int = 4,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> LocalIngestReport:
        """Scan and losslessly ingest every document and dataset under `paths` into the KB."""
        now_year = current_year or datetime.now(timezone.utc).year
        manifest = scan_local_paths(paths)
        existing_by_sha = self._existing_sha_index(ctx)

        if on_progress:
            on_progress(
                f"本地目录扫描完成：{len(manifest.documents)} 篇文献、{len(manifest.datasets)} 份数据文件"
                + (f"（跳过 {len(manifest.unsupported)} 个不支持的文件）" if manifest.unsupported else "")
            )

        sem = asyncio.Semaphore(max(1, concurrency))
        ingested_sources: List[InfoSource] = []
        dataset_records: List[IngestedLocalDataset] = []
        all_gap_notes: List[GapReadingNote] = []
        skipped_existing: List[str] = []
        failed_files: List[str] = []
        total_chunks = 0
        ingested_docs_count = 0
        ingested_ds_count = 0

        # Prepare document tasks
        doc_work: List[Tuple[Path, str]] = []
        for dp in manifest.documents:
            sha = _file_sha256(dp)
            if sha in existing_by_sha:
                skipped_existing.append(str(dp))
                continue
            doc_work.append((dp, sha))

        # Prepare dataset tasks
        ds_work: List[Tuple[Path, str]] = []
        for dp in manifest.datasets:
            sha = _file_sha256(dp)
            if sha in existing_by_sha:
                skipped_existing.append(str(dp))
                continue
            ds_work.append((dp, sha))

        async def _doc_worker(doc_path: Path, sha: str):
            async with sem:
                if on_progress:
                    on_progress(f"本地文献直接入库：{doc_path.name}")
                return await self._ingest_document(
                    ctx=ctx,
                    doc_path=doc_path,
                    file_sha=sha,
                    topic=topic,
                    active_gaps=active_gaps,
                    current_year=now_year,
                )

        async def _ds_worker(data_path: Path, sha: str):
            async with sem:
                if on_progress:
                    on_progress(f"本地数据挂载与剖析入库：{data_path.name}")
                return await self._ingest_dataset(
                    ctx=ctx,
                    data_path=data_path,
                    file_sha=sha,
                    topic=topic,
                    active_gaps=active_gaps,
                    current_year=now_year,
                )

        doc_results = await asyncio.gather(*(_doc_worker(p, s) for p, s in doc_work), return_exceptions=True)
        for (dp, _), res in zip(doc_work, doc_results):
            if isinstance(res, BaseException):
                failed_files.append(f"{dp.name}: {res}")
                continue
            src, chks, notes = res
            ingested_sources.append(src)
            total_chunks += len(chks)
            all_gap_notes.extend(notes)
            ingested_docs_count += 1

        ds_results = await asyncio.gather(*(_ds_worker(p, s) for p, s in ds_work), return_exceptions=True)
        for (dp, _), res in zip(ds_work, ds_results):
            if isinstance(res, BaseException):
                failed_files.append(f"{dp.name}: {res}")
                continue
            src, chks, notes, ds_rec = res
            ingested_sources.append(src)
            dataset_records.append(ds_rec)
            total_chunks += len(chks)
            all_gap_notes.extend(notes)
            ingested_ds_count += 1

        landscape: Optional[TopicLandscapeView] = None
        if rebuild_topic_tree and self.topic_tree_builder is not None and self.store.list_sources(ctx, include_banned=False):
            if on_progress:
                on_progress("更新 L4 分层主题导览树")
            landscape = await self.topic_tree_builder.build_tree(
                ctx=ctx,
                research_topic=topic or "Local Curated Knowledge Base",
                memory=self.store.load_working_memory(ctx),
            )

        return LocalIngestReport(
            scanned_documents=len(manifest.documents),
            scanned_datasets=len(manifest.datasets),
            ingested_documents=ingested_docs_count,
            ingested_datasets=ingested_ds_count,
            skipped_existing=skipped_existing,
            unsupported_files=[f"{p}: {reason}" for p, reason in manifest.unsupported],
            failed_files=failed_files,
            total_chunks_stored=total_chunks,
            total_claims_extracted=sum(len(s.claims) for s in ingested_sources),
            ingested_sources=ingested_sources,
            dataset_records=dataset_records,
            gap_notes=all_gap_notes,
            landscape=landscape,
        )
