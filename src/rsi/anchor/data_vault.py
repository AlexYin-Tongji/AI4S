"""Immutable read-only private data vault with SHA-256 integrity verification."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from rsi.anchor.camel_guard import CaMeLGuard
from rsi.types import ActionKind, CallerContext, ResourceKind


class PublicDatasetProvenance(BaseModel):
    catalog_url: str
    download_url: str
    license_id: str
    objective_id: str
    source_title: str
    source_evidence: str = ""
    column_mapping: Dict[str, str]
    column_units: Dict[str, str] = Field(default_factory=dict)


class DataVaultEntry(BaseModel):
    dataset_id: str
    original_filename: str
    stored_path: str
    sha256: str
    size_bytes: int
    file_format: str
    row_count: Optional[int] = None
    columns: List[str] = []
    missing_rates: Dict[str, float] = {}
    description: str = ""
    registered_at: str
    source_kind: Literal["private_upload", "public_catalog"] = "private_upload"
    catalog_url: Optional[str] = None
    download_url: Optional[str] = None
    license_id: Optional[str] = None
    objective_id: Optional[str] = None
    source_title: Optional[str] = None
    source_evidence: Optional[str] = None
    column_mapping: Dict[str, str] = Field(default_factory=dict)
    column_units: Dict[str, str] = Field(default_factory=dict)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"


def _profile_delimited(path: Path, delimiter: str = ",") -> tuple[int, List[str], Dict[str, float]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        columns = [c for c in (reader.fieldnames or []) if c is not None]
        missing: Dict[str, int] = {c: 0 for c in columns}
        row_count = 0
        for row in reader:
            row_count += 1
            for c in columns:
                val = row.get(c)
                if val is None or str(val).strip() == "":
                    missing[c] += 1
    rates = {
        c: round(missing[c] / row_count, 4) if row_count > 0 else 0.0
        for c in columns
    }
    return row_count, columns, rates


def _profile_csv(path: Path) -> tuple[int, List[str], Dict[str, float]]:
    return _profile_delimited(path, delimiter=",")


def _profile_jsonl(path: Path) -> tuple[int, List[str], Dict[str, float]]:
    columns: List[str] = []
    col_set: set[str] = set()
    rows: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if isinstance(item, dict):
                rows.append(item)
                for k in item.keys():
                    ks = str(k)
                    if ks not in col_set:
                        col_set.add(ks)
                        columns.append(ks)
    row_count = len(rows)
    missing: Dict[str, int] = {c: 0 for c in columns}
    for r in rows:
        for c in columns:
            val = r.get(c)
            if val is None or str(val).strip() == "":
                missing[c] += 1
    rates = {
        c: round(missing[c] / row_count, 4) if row_count > 0 else 0.0
        for c in columns
    }
    return row_count, columns, rates


class ReadOnlyDataVault:
    """Manages immutable hashed copies of user-provided empirical datasets."""

    def __init__(self, vault_dir: Path) -> None:
        self.vault_dir = vault_dir
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.vault_dir / "manifest.json"
        if not self.manifest_path.exists():
            with self._manifest_writer():
                if not self.manifest_path.exists():
                    self._save_manifest([])

    @contextmanager
    def _manifest_writer(self):
        """Serialize atomic manifest replacements across CLI and web mounts."""
        with (self.vault_dir / ".manifest.lock").open("a+b") as lock:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def _load_manifest(self) -> List[DataVaultEntry]:
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return [DataVaultEntry.model_validate(item) for item in raw]

    def _save_manifest(self, entries: List[DataVaultEntry]) -> None:
        data = [e.model_dump(mode="json") for e in entries]
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.vault_dir, delete=False) as handle:
            staging = Path(handle.name)
            try:
                json.dump(data, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            except BaseException:
                handle.close()
                staging.unlink(missing_ok=True)
                raise
        try:
            os.replace(staging, self.manifest_path)
        finally:
            staging.unlink(missing_ok=True)

    def mount_file(
        self,
        ctx: CallerContext,
        source_path: Path,
        description: str = "",
        *,
        public_source: Optional[PublicDatasetProvenance] = None,
        original_filename: Optional[str] = None,
        expected_sha256: Optional[str] = None,
        deduplicate_by_sha256: bool = False,
    ) -> DataVaultEntry:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.DATA_VAULT, ActionKind.MOUNT_PRIVATE_DATA)
        src = Path(source_path).resolve()
        if not src.exists() or not src.is_file():
            raise FileNotFoundError(f"Private dataset file not found: {src}")

        dataset_id = f"ds_{uuid4().hex[:10]}"
        ext = src.suffix.lower() or ".bin"
        dest = (self.vault_dir / f"{dataset_id}{ext}").resolve()
        try:
            shutil.copyfile(src, dest)
            digest = _sha256_file(dest)
            if expected_sha256 is not None and digest != expected_sha256:
                raise ValueError(f"归档时输入文件发生变化，请等待写入完成后重试：{src.name}")
            row_count: Optional[int] = None
            columns: List[str] = []
            missing_rates: Dict[str, float] = {}
            if ext == ".csv":
                row_count, columns, missing_rates = _profile_csv(dest)
            elif ext == ".tsv":
                row_count, columns, missing_rates = _profile_delimited(dest, delimiter="\t")
            elif ext == ".jsonl":
                row_count, columns, missing_rates = _profile_jsonl(dest)
            elif ext == ".json":
                parsed = json.loads(dest.read_text(encoding="utf-8"))
                if isinstance(parsed, list):
                    row_count = len(parsed)
                    if parsed and isinstance(parsed[0], dict):
                        columns = [str(k) for k in parsed[0].keys()]
                        missing = {c: 0 for c in columns}
                        for row in parsed:
                            if isinstance(row, dict):
                                for c in columns:
                                    val = row.get(c)
                                    if val is None or str(val).strip() == "":
                                        missing[c] += 1
                        missing_rates = {
                            c: round(missing[c] / row_count, 4) if row_count > 0 else 0.0
                            for c in columns
                        }
                elif isinstance(parsed, dict):
                    columns = [str(k) for k in parsed.keys()]
                    list_lens = [len(v) for v in parsed.values() if isinstance(v, list)]
                    if list_lens:
                        row_count = max(list_lens)
            entry = DataVaultEntry(
                dataset_id=dataset_id, original_filename=original_filename or src.name,
                stored_path=dest.as_posix(), sha256=digest, size_bytes=dest.stat().st_size,
                file_format=ext.lstrip("."), row_count=row_count, columns=columns, missing_rates=missing_rates,
                description=description, registered_at=datetime.now(timezone.utc).isoformat(),
                source_kind="public_catalog" if public_source else "private_upload",
                **(public_source.model_dump() if public_source else {}),
            )
            with self._manifest_writer():
                entries = self._load_manifest()
                for previous in entries if public_source else []:
                    if (previous.source_kind == "public_catalog" and previous.sha256 == digest
                        and previous.objective_id == entry.objective_id
                        and previous.column_mapping == entry.column_mapping):
                        self.get_verified_path(ctx, previous.dataset_id)
                        dest.unlink()
                        return previous
                if deduplicate_by_sha256 and not public_source:
                    for previous in entries:
                        if previous.source_kind == "private_upload" and previous.sha256 == digest:
                            self.get_verified_path(ctx, previous.dataset_id)
                            dest.unlink()
                            return previous
                self._save_manifest([*entries, entry])
        except BaseException:
            dest.unlink(missing_ok=True)
            raise
        return entry

    def list_entries(self, ctx: CallerContext) -> List[DataVaultEntry]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.DATA_VAULT, ActionKind.READ)
        return self._load_manifest()

    def get_verified_path(self, ctx: CallerContext, dataset_id: str) -> Path:
        """Return dataset path only after verifying its SHA-256 matches the immutable manifest."""
        CaMeLGuard.assert_allowed(ctx, ResourceKind.DATA_VAULT, ActionKind.READ)
        for entry in self._load_manifest():
            if entry.dataset_id == dataset_id:
                path = Path(entry.stored_path)
                if not path.exists():
                    raise FileNotFoundError(f"Vault file missing for {dataset_id}: {path}")
                actual_hash = _sha256_file(path)
                if actual_hash != entry.sha256:
                    raise RuntimeError(
                        f"Data vault integrity violation for {dataset_id}: "
                        f"expected {entry.sha256}, got {actual_hash}"
                    )
                return path
        raise KeyError(f"Unknown dataset_id: {dataset_id}")
