"""Deterministic citation, DOI, and arXiv ID validator (blocks hallucinated references)."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import Optional
from urllib.parse import quote, unquote, urlsplit

import httpx
from pydantic import BaseModel

from rsi.types import VerificationStatus

DOI_RE = re.compile(r"^10\.\d{4,9}/[-._;()/:A-Za-z0-9]+$")
ARXIV_NEW_RE = re.compile(r"^(?:arXiv:)?(\d{2})(\d{2})\.(\d{4,5})(?:v\d+)?$", re.IGNORECASE)
ARXIV_OLD_RE = re.compile(r"^(?:arXiv:)?[a-z\-]+(?:\.[A-Z]{2})?/(\d{2})(\d{2})\d{3}(?:v\d+)?$", re.IGNORECASE)


class CitationVerificationResult(BaseModel):
    status: VerificationStatus
    reason: str
    canonical_doi: Optional[str] = None
    canonical_arxiv_id: Optional[str] = None
    matched_title: Optional[str] = None
    matched_year: Optional[int] = None


def _title_similarity(a: str, b: str) -> float:
    na = re.sub(r"\W+", " ", a.lower()).strip()
    nb = re.sub(r"\W+", " ", b.lower()).strip()
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb).ratio()


class CitationVerifier:
    """Validates bibliographic metadata structurally and (optionally) via CrossRef / OpenAlex."""

    def __init__(self, online: bool = False, timeout_seconds: float = 10.0, allow_grey_literature: bool = False) -> None:
        self.online = online
        self.timeout_seconds = timeout_seconds
        self.allow_grey_literature = allow_grey_literature

    @staticmethod
    def validate_arxiv_id(arxiv_id: str, current_year: Optional[int] = None) -> tuple[bool, str]:
        now_year = current_year or datetime.now(timezone.utc).year
        now_yy = now_year % 100
        cleaned = arxiv_id.strip()
        m_new = ARXIV_NEW_RE.match(cleaned)
        if m_new:
            yy, mm = int(m_new.group(1)), int(m_new.group(2))
            if not (1 <= mm <= 12):
                return False, f"Invalid arXiv month '{mm:02d}' in {arxiv_id}"
            # Modern arXiv IDs started April 2007 (0704) and cannot exceed current year
            if yy < 7 or yy > now_yy:
                return False, f"Out-of-range arXiv year '20{yy:02d}' in {arxiv_id}"
            return True, "Valid modern arXiv ID format"

        m_old = ARXIV_OLD_RE.match(cleaned)
        if m_old:
            yy, mm = int(m_old.group(1)), int(m_old.group(2))
            if not (1 <= mm <= 12):
                return False, f"Invalid legacy arXiv month '{mm:02d}'"
            return True, "Valid legacy arXiv ID format"

        return False, f"Malformed arXiv ID: {arxiv_id}"

    @staticmethod
    def validate_doi(doi: str) -> tuple[bool, str]:
        cleaned = doi.strip().removeprefix("https://doi.org/").removeprefix("http://doi.org/")
        if DOI_RE.match(cleaned):
            return True, cleaned
        return False, f"Malformed DOI: {doi}"

    async def verify(
        self,
        title: str,
        pub_year: Optional[int],
        doi: Optional[str] = None,
        arxiv_id: Optional[str] = None,
        url: Optional[str] = None,
        current_year: Optional[int] = None,
        authors: Optional[list[str]] = None,
        retrieved_from: Optional[str] = None,
    ) -> CitationVerificationResult:
        now_year = current_year or datetime.now(timezone.utc).year
        if not title or len(title.strip()) < 4:
            return CitationVerificationResult(status=VerificationStatus.FAILED, reason="Title too short or empty")
        if pub_year is not None and not (1900 <= pub_year <= now_year + 1):
            return CitationVerificationResult(
                status=VerificationStatus.FAILED,
                reason=f"Publication year {pub_year} out of valid range [1900, {now_year + 1}]",
            )

        link = urlsplit(url or "")
        if link.hostname in {"doi.org", "dx.doi.org"} and not doi:
            doi = unquote(link.path.lstrip("/"))
        if link.hostname in {"zenodo.org", "www.zenodo.org"} and not doi:
            record = re.fullmatch(r"/records?/(\d+)/?", link.path)
            if record:
                doi = f"10.5281/zenodo.{record.group(1)}"
        if link.hostname == "arxiv.org" and link.path.startswith("/abs/") and not arxiv_id:
            arxiv_id = link.path[5:].rstrip("/")
        canonical_doi: Optional[str] = None
        if doi:
            ok, msg = self.validate_doi(doi)
            if not ok:
                return CitationVerificationResult(status=VerificationStatus.FAILED, reason=msg)
            canonical_doi = msg

        canonical_arxiv: Optional[str] = None
        if arxiv_id:
            ok, msg = self.validate_arxiv_id(arxiv_id, current_year=now_year)
            if not ok:
                return CitationVerificationResult(status=VerificationStatus.FAILED, reason=msg)
            canonical_arxiv = arxiv_id.strip().removeprefix("arXiv:").removeprefix("arxiv:")

        if url and not (url.startswith("http://") or url.startswith("https://")):
            return CitationVerificationResult(
                status=VerificationStatus.FAILED,
                reason=f"Invalid URL scheme: {url}",
            )

        if not self.online:
            return CitationVerificationResult(
                status=VerificationStatus.FORMAT_VALID_UNCHECKED,
                reason="Passed deterministic format checks (offline mode)",
                canonical_doi=canonical_doi,
                canonical_arxiv_id=canonical_arxiv,
            )

        ids = {"canonical_doi": canonical_doi, "canonical_arxiv_id": canonical_arxiv}
        # These adapters return original metadata directly from the official catalogs, before Q-LLM.
        from_catalog = (
            (retrieved_from == "openalex" and link.hostname == "openalex.org" and re.fullmatch(r"/W\d+", link.path))
            or (retrieved_from == "arxiv" and link.hostname == "arxiv.org" and canonical_arxiv and link.path == f"/abs/{canonical_arxiv}")
            or (retrieved_from == "semantic_scholar" and link.hostname in {"www.semanticscholar.org", "semanticscholar.org"})
        )
        if pub_year is not None and from_catalog:
            return CitationVerificationResult(status=VerificationStatus.VERIFIED,
                reason=f"Metadata retrieved directly from {retrieved_from}", matched_title=title,
                matched_year=pub_year, **ids)
        if not canonical_doi and not canonical_arxiv:
            if self.allow_grey_literature and url and link.scheme == "https" and link.hostname:
                try:
                    async with httpx.AsyncClient(timeout=self.timeout_seconds, follow_redirects=True) as client:
                        resp = await client.head(url)
                        if resp.status_code >= 400:
                            resp = await client.get(url)
                        if 200 <= resp.status_code < 400:
                            return CitationVerificationResult(
                                status=VerificationStatus.GREY_VERIFIED,
                                reason=f"灰文献链接在线可达 (HTTP {resp.status_code})，按降权灰文献准入",
                                matched_title=title,
                                matched_year=pub_year,
                                **ids,
                            )
                except httpx.HTTPError:
                    pass
            return CitationVerificationResult(status=VerificationStatus.FORMAT_VALID_UNCHECKED,
                reason="缺少可独立核验的目录记录、DOI 或 arXiv ID", **ids)

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                if canonical_doi:
                    encoded = quote(canonical_doi, safe="/")
                    resp = await client.get(f"https://api.crossref.org/works/{encoded}")
                    if resp.status_code == 404:
                        authority = "DataCite"
                        resp = await client.get(f"https://api.datacite.org/dois/{encoded}")
                        resp.raise_for_status()
                        meta = resp.json()["data"]["attributes"]
                        titles = [item["title"] for item in meta["titles"]]
                        years = [int(meta["publicationYear"])]
                        names = [a.get("familyName") or a.get("name", "") for a in meta.get("creators", [])]
                    else:
                        authority = "Crossref"
                        resp.raise_for_status()
                        meta = resp.json()["message"]
                        titles = meta["title"]
                        years = [int(meta[key]["date-parts"][0][0]) for key in
                                 ("published", "published-print", "published-online", "issued")
                                 if meta.get(key, {}).get("date-parts")]
                        names = [a.get("family") or a.get("name", "") for a in meta.get("author", [])]
                else:
                    authority = "arXiv"
                    resp = await client.get("https://export.arxiv.org/api/query", params={"id_list": canonical_arxiv})
                    resp.raise_for_status()
                    ns = {"a": "http://www.w3.org/2005/Atom"}
                    entry = ET.fromstring(resp.content).find("a:entry", ns)
                    if entry is None:
                        raise ValueError("arXiv ID not found")
                    returned_id = (entry.findtext("a:id", "", ns)).partition("/abs/")[2]
                    if re.sub(r"v\d+$", "", returned_id) != re.sub(r"v\d+$", "", canonical_arxiv):
                        raise ValueError("arXiv ID mismatch")
                    titles = [entry.findtext("a:title", "", ns)]
                    years = [int(entry.findtext("a:published", "", ns)[:4])]
                    names = [a.text or "" for a in entry.findall("a:author/a:name", ns)]
        except (httpx.HTTPError, ValueError, IndexError, KeyError, TypeError, ET.ParseError) as exc:
            return CitationVerificationResult(status=VerificationStatus.FORMAT_VALID_UNCHECKED,
                reason=f"无法取得权威元数据（{type(exc).__name__}）", **ids)

        matched = max(titles, key=lambda item: _title_similarity(title, item), default="")
        similarity = _title_similarity(title, matched)
        authors_match = not authors or any(
            set(re.findall(r"\w+", name.casefold())) & set(re.findall(r"\w+", supplied.casefold()))
            for name in names for supplied in authors
        )
        year = pub_year if pub_year in years else next(iter(years), None)
        valid = (similarity >= 0.80 and year is not None and 1900 <= year <= now_year + 1
                 and (pub_year is None or pub_year in years) and authors_match)
        return CitationVerificationResult(
            status=VerificationStatus.VERIFIED if valid else VerificationStatus.FAILED,
            reason=f"{authority} 标题匹配度 {similarity:.2f}，年份 {years}，作者匹配 {authors_match}",
            matched_title=matched, matched_year=year, **ids,
        )
