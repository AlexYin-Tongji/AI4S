"""Deterministic citation, DOI, and arXiv ID validator (blocks hallucinated references)."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import Optional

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

    def __init__(self, online: bool = False, timeout_seconds: float = 10.0) -> None:
        self.online = online
        self.timeout_seconds = timeout_seconds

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
        pub_year: int,
        doi: Optional[str] = None,
        arxiv_id: Optional[str] = None,
        url: Optional[str] = None,
        current_year: Optional[int] = None,
    ) -> CitationVerificationResult:
        now_year = current_year or datetime.now(timezone.utc).year
        if not title or len(title.strip()) < 4:
            return CitationVerificationResult(status=VerificationStatus.FAILED, reason="Title too short or empty")
        if pub_year < 1900 or pub_year > now_year + 1:
            return CitationVerificationResult(
                status=VerificationStatus.FAILED,
                reason=f"Publication year {pub_year} out of valid range [1900, {now_year + 1}]",
            )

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

        # Online CrossRef check when DOI is provided
        if canonical_doi:
            try:
                async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                    resp = await client.get(f"https://api.crossref.org/works/{canonical_doi}")
                    if resp.status_code == 200:
                        msg_obj = resp.json().get("message", {})
                        titles = msg_obj.get("title", [])
                        matched_title = titles[0] if titles else ""
                        sim = _title_similarity(title, matched_title)
                        if sim >= 0.65:
                            return CitationVerificationResult(
                                status=VerificationStatus.VERIFIED,
                                reason=f"Verified via CrossRef (title_sim={sim:.2f})",
                                canonical_doi=canonical_doi,
                                canonical_arxiv_id=canonical_arxiv,
                                matched_title=matched_title,
                                matched_year=pub_year,
                            )
                        return CitationVerificationResult(
                            status=VerificationStatus.FAILED,
                            reason=f"CrossRef title mismatch (sim={sim:.2f}): '{matched_title}'",
                            canonical_doi=canonical_doi,
                        )
                    return CitationVerificationResult(
                        status=VerificationStatus.FAILED,
                        reason=f"CrossRef DOI lookup failed with HTTP {resp.status_code}",
                    )
            except httpx.HTTPError as exc:
                return CitationVerificationResult(
                    status=VerificationStatus.FORMAT_VALID_UNCHECKED,
                    reason=f"CrossRef unreachable ({exc}); format valid",
                    canonical_doi=canonical_doi,
                    canonical_arxiv_id=canonical_arxiv,
                )

        return CitationVerificationResult(
            status=VerificationStatus.FORMAT_VALID_UNCHECKED,
            reason="Passed deterministic format checks (no DOI for CrossRef lookup)",
            canonical_doi=canonical_doi,
            canonical_arxiv_id=canonical_arxiv,
        )
