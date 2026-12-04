"""Full-text DocumentFetcher (Local / arXiv HTML / Europe PMC XML / OA PDF) and StructureAwareChunker."""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from html import unescape
from pathlib import Path
from typing import List, Optional, Tuple

import httpx

from rsi.anchor.ledger import canonical_hash
from rsi.kb.info.models import DocumentChunk, RawSearchHit
from rsi.kb.info.pdf_parser import PDFParserBackend, parse_pdf_bytes_to_markdown
from rsi.types import ReadingDepth, SectionRole

_SECTION_PATTERNS: List[Tuple[SectionRole, Tuple[str, ...]]] = [
    (SectionRole.ABSTRACT, ("abstract", "summary", "摘要")),
    (SectionRole.LIMITATIONS, ("limitation", "threats to validity", "caveat", "failure mode", "局限", "不足", "边界")),
    (SectionRole.CONCLUSION, ("conclusion", "concluding", "future work", "结论", "总结", "展望")),
    (SectionRole.RESULTS, ("result", "finding", "evaluation", "ablation", "performance", "benchmark", "结果", "消融", "评估")),
    (SectionRole.DISCUSSION, ("discussion", "implication", "interpretation", "analysis", "讨论", "分析")),
    (
        SectionRole.METHODOLOGY,
        ("materials and methods", "method", "methodology", "approach", "model", "framework", "architecture", "algorithm", "theory", "formulation", "方法", "模型", "理论", "推导"),
    ),
    (
        SectionRole.EXPERIMENTAL_SETUP,
        ("experimental setup", "experiment", "dataset", "data collection", "materials", "protocol", "implementation detail", "实验设置", "数据集", "实验设计"),
    ),
    (SectionRole.BACKGROUND, ("related work", "background", "literature review", "preliminar", "背景", "相关工作", "文献综述")),
    (SectionRole.INTRODUCTION, ("introduction", "overview", "motivation", "引言", "绪论", "概述")),
    (SectionRole.APPENDIX, ("appendix", "supplementary", "proof", "附录", "补充材料")),
]


def classify_section_role(heading: str) -> SectionRole:
    """Map an arbitrary English/Chinese paper heading to a canonical cross-disciplinary SectionRole."""
    stripped = re.sub(
        r"^(?:(?:\d+(?:\.\d+)*|[IVXLC]+)\s*[.):\-–—]\s*|\d+(?:\.\d+)*\s+)",
        "",
        heading.strip(),
    )
    cleaned = stripped.strip().lower()
    if not cleaned:
        return SectionRole.OTHER
    for role, keywords in _SECTION_PATTERNS:
        if any(kw in cleaned for kw in keywords):
            return role
    return SectionRole.OTHER


def estimate_tokens(text: str) -> int:
    """Fast bilingual token estimator (ASCII words + CJK chars)."""
    ascii_words = len(re.findall(r"[A-Za-z0-9_]+", text))
    cjk_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    return max(1, int(ascii_words * 1.3 + cjk_chars * 1.1))


def strip_html_to_markdown(html_text: str, max_chars: int = 120_000) -> str:
    """Convert arXiv / OA HTML into heading-structured Markdown preserving sections & tables."""
    cleaned = re.sub(r"(?is)<(script|style|nav|footer|header|aside)[^>]*>.*?</\1>", " ", html_text)
    cleaned = re.sub(r"(?is)<h1[^>]*>(.*?)</h1>", r"\n\n# \1\n\n", cleaned)
    cleaned = re.sub(r"(?is)<h2[^>]*>(.*?)</h2>", r"\n\n## \1\n\n", cleaned)
    cleaned = re.sub(r"(?is)<h3[^>]*>(.*?)</h3>", r"\n\n### \1\n\n", cleaned)
    cleaned = re.sub(r"(?is)<h4[^>]*>(.*?)</h4>", r"\n\n#### \1\n\n", cleaned)
    cleaned = re.sub(r"(?is)<tr[^>]*>(.*?)</tr>", lambda m: "\n| " + re.sub(r"(?is)</t[dh]>\s*<t[dh][^>]*>", " | ", m.group(1)) + " |\n", cleaned)
    cleaned = re.sub(r"(?i)</(p|div|li|section|article)>", "\n\n", cleaned)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = unescape(cleaned)
    out_lines: List[str] = []
    for raw_ln in cleaned.splitlines():
        ln = re.sub(r"[ \t]+", " ", raw_ln).strip()
        if ln:
            out_lines.append(ln)
        elif out_lines and out_lines[-1] != "":
            out_lines.append("")
    return "\n".join(out_lines)[:max_chars].strip()


def parse_europepmc_xml_to_markdown(xml_text: str, max_chars: int = 120_000) -> str:
    """Convert Europe PMC JATS full-text XML into clean Markdown with section headings."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return ""

    blocks: List[str] = []
    abstract_el = root.find(".//abstract")
    if abstract_el is not None:
        abs_txt = " ".join(t.strip() for t in abstract_el.itertext() if t and t.strip())
        if abs_txt:
            blocks.append(f"# Abstract\n\n{abs_txt}")

    def _walk_sec(sec_el: ET.Element, depth: int) -> None:
        title_el = sec_el.find("title")
        heading = " ".join(title_el.itertext()).strip() if title_el is not None else ""
        if heading:
            blocks.append(f"{'#' * min(depth, 4)} {heading}")
        for child in sec_el:
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                p_txt = " ".join(t.strip() for t in child.itertext() if t and t.strip())
                if p_txt:
                    blocks.append(p_txt)
            elif tag == "sec":
                _walk_sec(child, depth + 1)

    body = root.find(".//body")
    if body is not None:
        for sec in body.findall("sec"):
            _walk_sec(sec, 1)

    return "\n\n".join(blocks)[:max_chars].strip()


_PDF_HEADING_RE = re.compile(
    r"^(?:(?:\d+(?:\.\d+){0,2}|[IVXLC]+)\.?\s+[A-Z\u4e00-\u9fff][^\n]{2,90}|"
    r"(?:Abstract|Introduction|Related Work|Background|Methods?|Methodology|Experiments?|"
    r"Experimental Setup|Results?|Discussion|Limitations?|Conclusion|References|Appendix|"
    r"摘要|引言|相关工作|研究方法|实验设置|实验结果|讨论|局限性|结论))$",
    re.IGNORECASE,
)


def extract_pdf_bytes_to_markdown(
    pdf_bytes: bytes,
    max_chars: int = 120_000,
    backend: PDFParserBackend = "auto",
) -> str:
    """Extract layout-aware structured Markdown from PDF bytes (PyMuPDF4LLM / Docling / Marker / pypdf)."""
    return parse_pdf_bytes_to_markdown(pdf_bytes, max_chars=max_chars, backend=backend).markdown


def parse_elsevier_xml_to_markdown(xml_text: str, max_chars: int = 120_000) -> str:
    """Convert Elsevier ScienceDirect TDM full-text XML into heading-structured Markdown."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return ""

    blocks: List[str] = []
    for elem in root.iter():
        tag = elem.tag.rsplit("}", 1)[-1].lower()
        if tag in ("title", "section-title"):
            txt = " ".join(t.strip() for t in elem.itertext() if t and t.strip())
            if txt:
                blocks.append(f"## {txt}")
        elif tag in ("para", "simple-para", "abstract-sec"):
            txt = " ".join(t.strip() for t in elem.itertext() if t and t.strip())
            if txt and len(txt) >= 20:
                blocks.append(txt)
    return "\n\n".join(blocks)[:max_chars].strip()


_PAYWALL_OR_BOT_MARKERS = (
    "verify you are human",
    "just a moment...",
    "enable javascript and cookies",
    "access denied",
    "purchase pdf",
    "get access",
    "institutional sign in",
    "subscribe to read",
)


def _looks_like_real_article_markdown(md: str, is_html: bool = False) -> bool:
    if len(md) < 800:
        return False
    if is_html:
        low = md[:2000].lower()
        if any(m in low for m in _PAYWALL_OR_BOT_MARKERS) and len(md) < 4000:
            return False
    return True


@dataclass(frozen=True)
class FetchedDocument:
    raw_markdown: str
    reading_depth: ReadingDepth
    origin: str
    content_hash: str
    original_bytes: Optional[bytes] = None
    original_ext: str = ""
    original_mime: str = ""


class DocumentFetcher:
    """Downloads or loads full-text scientific documents with multi-source OA & authorized TDM waterfall."""

    def __init__(
        self,
        online: bool = True,
        timeout_seconds: float = 15.0,
        max_bytes: int = 8_000_000,
        max_chars: int = 120_000,
        unpaywall_email: str = "",
        core_api_key: str = "",
        elsevier_api_key: str = "",
        elsevier_insttoken: str = "",
        springer_api_key: str = "",
        pdf_backend: PDFParserBackend = "auto",
    ) -> None:
        self.online = online
        self.timeout_seconds = timeout_seconds
        self.max_bytes = max_bytes
        self.max_chars = max_chars
        self.unpaywall_email = unpaywall_email.strip()
        self.core_api_key = core_api_key.strip()
        self.elsevier_api_key = elsevier_api_key.strip()
        self.elsevier_insttoken = elsevier_insttoken.strip()
        self.springer_api_key = springer_api_key.strip()
        self.pdf_backend: PDFParserBackend = pdf_backend

    @classmethod
    def from_settings(cls, settings: "RSISettings", online: Optional[bool] = None) -> "DocumentFetcher":  # type: ignore[name-defined]
        raw_backend = (settings.pdf_parser_backend or "auto").strip().lower()
        backend: PDFParserBackend = (
            raw_backend if raw_backend in ("auto", "pymupdf4llm", "docling", "marker", "pypdf") else "auto"  # type: ignore[assignment]
        )
        return cls(
            online=settings.online_citation_verify if online is None else online,
            unpaywall_email=settings.unpaywall_email or settings.openalex_email,
            core_api_key=settings.core_api_key,
            elsevier_api_key=settings.elsevier_api_key,
            elsevier_insttoken=settings.elsevier_insttoken,
            springer_api_key=settings.springer_api_key,
            pdf_backend=backend,
        )

    async def _fetch_url_as_doc(
        self,
        client: httpx.AsyncClient,
        url: str,
        origin_prefix: str = "oa",
    ) -> Optional[FetchedDocument]:
        try:
            resp = await client.get(url)
            if resp.status_code != 200:
                return None
            ctype = (resp.headers.get("content-type") or "").lower()
            payload = resp.content[: self.max_bytes]
            if not payload:
                return None
            is_actual_pdf = payload.lstrip()[:4] == b"%PDF"
            if is_actual_pdf or ("pdf" in ctype and not payload.lstrip()[:16].lower().startswith((b"<!doctype", b"<html"))):
                md = extract_pdf_bytes_to_markdown(payload, max_chars=self.max_chars, backend=self.pdf_backend)
                if _looks_like_real_article_markdown(md, is_html=False):
                    return FetchedDocument(
                        raw_markdown=md,
                        reading_depth=ReadingDepth.FULL_TEXT_CHUNKED,
                        origin=f"{origin_prefix}_pdf",
                        content_hash=canonical_hash(md),
                        original_bytes=payload,
                        original_ext=".pdf",
                        original_mime="application/pdf",
                    )
            elif "xml" in ctype:
                xml_txt = payload.decode("utf-8", errors="ignore")
                md = parse_europepmc_xml_to_markdown(xml_txt, max_chars=self.max_chars)
                if not _looks_like_real_article_markdown(md, is_html=False):
                    md = parse_elsevier_xml_to_markdown(xml_txt, max_chars=self.max_chars)
                if _looks_like_real_article_markdown(md, is_html=False):
                    return FetchedDocument(
                        raw_markdown=md,
                        reading_depth=ReadingDepth.FULL_TEXT_CHUNKED,
                        origin=f"{origin_prefix}_xml",
                        content_hash=canonical_hash(md),
                        original_bytes=payload,
                        original_ext=".xml",
                        original_mime="application/xml",
                    )
            elif "html" in ctype or "text" in ctype:
                md = strip_html_to_markdown(payload.decode("utf-8", errors="ignore"), max_chars=self.max_chars)
                if _looks_like_real_article_markdown(md, is_html=True):
                    return FetchedDocument(
                        raw_markdown=md,
                        reading_depth=ReadingDepth.FULL_TEXT_CHUNKED,
                        origin=f"{origin_prefix}_html",
                        content_hash=canonical_hash(md),
                        original_bytes=payload,
                        original_ext=".html",
                        original_mime="text/html",
                    )
        except httpx.HTTPError:
            return None
        return None

    async def _fetch_europepmc_xml(self, client: httpx.AsyncClient, pmcid: str) -> Optional[FetchedDocument]:
        clean_pmc = pmcid.strip().upper()
        if not clean_pmc.startswith("PMC"):
            clean_pmc = f"PMC{clean_pmc}"
        try:
            resp = await client.get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{clean_pmc}/fullTextXML")
            if resp.status_code == 200:
                payload = resp.content[: self.max_bytes]
                md = parse_europepmc_xml_to_markdown(payload.decode("utf-8", errors="ignore"), max_chars=self.max_chars)
                if _looks_like_real_article_markdown(md, is_html=False):
                    return FetchedDocument(
                        raw_markdown=md,
                        reading_depth=ReadingDepth.FULL_TEXT_CHUNKED,
                        origin="europepmc_xml",
                        content_hash=canonical_hash(md),
                        original_bytes=payload,
                        original_ext=".xml",
                        original_mime="application/xml",
                    )
        except httpx.HTTPError:
            return None
        return None

    async def _resolve_doi_legal_fulltext(
        self,
        client: httpx.AsyncClient,
        doi: str,
        tried_urls: set[str],
    ) -> Optional[FetchedDocument]:
        clean_doi = doi.strip().removeprefix("https://doi.org/").removeprefix("http://doi.org/")
        if not clean_doi:
            return None

        # A. Free Europe PMC DOI -> PMCID XML lookup (covers thousands of OA journals across disciplines)
        try:
            epmc = await client.get(
                "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                params={"query": f'DOI:"{clean_doi}"', "format": "json", "resultType": "lite", "pageSize": 1},
            )
            if epmc.status_code == 200:
                rows = (epmc.json().get("resultList") or {}).get("result") or []
                if rows and rows[0].get("pmcid"):
                    doc = await self._fetch_europepmc_xml(client, str(rows[0]["pmcid"]))
                    if doc is not None:
                        return doc
        except httpx.HTTPError:
            pass

        # B. Free Unpaywall legal OA lookup (prioritizing repository PDFs over publisher pages)
        email = self.unpaywall_email or "scientific-rsi@example.org"
        try:
            ur = await client.get(f"https://api.unpaywall.org/v2/{clean_doi}", params={"email": email})
            if ur.status_code == 200:
                data = ur.json()
                locs = data.get("oa_locations") or []
                repo_pdfs = [loc.get("url_for_pdf") for loc in locs if loc.get("host_type") == "repository" and loc.get("url_for_pdf")]
                pub_pdfs = [loc.get("url_for_pdf") for loc in locs if loc.get("host_type") != "repository" and loc.get("url_for_pdf")]
                landings = [loc.get("url_for_landing_page") for loc in locs if loc.get("url_for_landing_page")]
                for u in [*repo_pdfs, *pub_pdfs, *landings]:
                    if not u or u in tried_urls:
                        continue
                    tried_urls.add(u)
                    doc = await self._fetch_url_as_doc(client, u, origin_prefix="unpaywall")
                    if doc is not None:
                        return doc
        except httpx.HTTPError:
            pass

        # C. Optional free CORE API lookup (open-access repositories)
        if self.core_api_key:
            try:
                cr = await client.get(
                    "https://api.core.ac.uk/v3/search/works/",
                    params={"q": f'doi:"{clean_doi}"', "limit": 1},
                    headers={"Authorization": f"Bearer {self.core_api_key}"},
                )
                if cr.status_code == 200:
                    results = cr.json().get("results") or []
                    if results:
                        item = results[0]
                        dl = item.get("downloadUrl")
                        if dl and dl not in tried_urls:
                            tried_urls.add(dl)
                            doc = await self._fetch_url_as_doc(client, dl, origin_prefix="core")
                            if doc is not None:
                                return doc
                        ft = (item.get("fullText") or "").strip()
                        if len(ft) >= 800:
                            md = ft[: self.max_chars]
                            return FetchedDocument(
                                raw_markdown=md,
                                reading_depth=ReadingDepth.FULL_TEXT_CHUNKED,
                                origin="core_fulltext",
                                content_hash=canonical_hash(md),
                                original_bytes=md.encode("utf-8"),
                                original_ext=".txt",
                                original_mime="text/plain",
                            )
            except httpx.HTTPError:
                pass

        # D. Optional authorized Elsevier ScienceDirect TDM API (user's API key + optional InstToken)
        if self.elsevier_api_key and clean_doi.startswith("10.1016/"):
            headers = {"X-ELS-APIKey": self.elsevier_api_key, "Accept": "application/xml"}
            if self.elsevier_insttoken:
                headers["X-ELS-Insttoken"] = self.elsevier_insttoken
            try:
                er = await client.get(
                    f"https://api.elsevier.com/content/article/doi/{clean_doi}",
                    headers=headers,
                )
                if er.status_code == 200:
                    payload = er.content[: self.max_bytes]
                    md = parse_elsevier_xml_to_markdown(payload.decode("utf-8", errors="ignore"), max_chars=self.max_chars)
                    if _looks_like_real_article_markdown(md, is_html=False):
                        return FetchedDocument(
                            raw_markdown=md,
                            reading_depth=ReadingDepth.FULL_TEXT_CHUNKED,
                            origin="elsevier_tdm_xml",
                            content_hash=canonical_hash(md),
                            original_bytes=payload,
                            original_ext=".xml",
                            original_mime="application/xml",
                        )
            except httpx.HTTPError:
                pass

        # E. Optional authorized Springer Nature OpenAccess / TDM API
        if self.springer_api_key and clean_doi.startswith(("10.1007/", "10.1038/", "10.1186/")):
            try:
                sr = await client.get(
                    "https://api.springernature.com/openaccess/jats",
                    params={"q": f"doi:{clean_doi}", "api_key": self.springer_api_key},
                )
                if sr.status_code == 200:
                    payload = sr.content[: self.max_bytes]
                    md = parse_europepmc_xml_to_markdown(payload.decode("utf-8", errors="ignore"), max_chars=self.max_chars)
                    if _looks_like_real_article_markdown(md, is_html=False):
                        return FetchedDocument(
                            raw_markdown=md,
                            reading_depth=ReadingDepth.FULL_TEXT_CHUNKED,
                            origin="springer_oa_jats",
                            content_hash=canonical_hash(md),
                            original_bytes=payload,
                            original_ext=".xml",
                            original_mime="application/xml",
                        )
            except httpx.HTTPError:
                pass

        return None

    async def fetch(self, hit: RawSearchHit, fetch_full_text: bool = True) -> FetchedDocument:
        # 1. Local file path
        if hit.local_path:
            p = Path(hit.local_path)
            if p.is_file():
                suffix = p.suffix.lower()
                raw_bytes = p.read_bytes()[: self.max_bytes]
                if suffix == ".pdf":
                    md = extract_pdf_bytes_to_markdown(raw_bytes, max_chars=self.max_chars, backend=self.pdf_backend)
                    mime = "application/pdf"
                elif suffix in (".html", ".htm"):
                    md = strip_html_to_markdown(raw_bytes.decode("utf-8", errors="ignore"), max_chars=self.max_chars)
                    mime = "text/html"
                else:
                    md = raw_bytes.decode("utf-8", errors="ignore")[: self.max_chars]
                    mime = "text/markdown" if suffix in (".md", ".markdown") else "text/plain"
                if len(md.strip()) >= 10:
                    return FetchedDocument(
                        raw_markdown=md,
                        reading_depth=ReadingDepth.FULL_TEXT_CHUNKED,
                        origin="local_file",
                        content_hash=canonical_hash(md),
                        original_bytes=raw_bytes,
                        original_ext=suffix or ".txt",
                        original_mime=mime,
                    )

        # 2. Pre-populated full text (e.g. MockCorpusConnector or pre-fetched cache)
        if fetch_full_text and hit.full_text and len(hit.full_text.strip()) >= 180:
            md = hit.full_text[: self.max_chars].strip()
            return FetchedDocument(
                raw_markdown=md,
                reading_depth=ReadingDepth.FULL_TEXT_CHUNKED,
                origin="inline_full_text",
                content_hash=canonical_hash(md),
            )

        if not self.online or not fetch_full_text:
            fallback = f"# Abstract\n\n{hit.raw_text}".strip()
            return FetchedDocument(
                raw_markdown=fallback,
                reading_depth=ReadingDepth.ABSTRACT_ONLY,
                origin="abstract_fallback",
                content_hash=canonical_hash(fallback),
            )

        # 3. Online multi-source waterfall:
        #    arXiv HTML -> arXiv PDF -> Europe PMC XML -> Candidate/OA URLs -> DOI OA/TDM lookup
        tried_urls: set[str] = set()
        async with httpx.AsyncClient(
            timeout=self.timeout_seconds,
            follow_redirects=True,
            headers={
                "User-Agent": "Scientific-RSI-L4/3.0 (mailto:scientific-rsi@example.org)",
                "Accept": "application/pdf,application/xml,text/html;q=0.9,*/*;q=0.8",
            },
        ) as client:
            if hit.arxiv_id:
                clean_id = hit.arxiv_id.strip().removeprefix("arXiv:").removeprefix("arxiv:")
                html_u = f"https://arxiv.org/html/{clean_id}"
                tried_urls.add(html_u)
                doc = await self._fetch_url_as_doc(client, html_u, origin_prefix="arxiv")
                if doc is not None:
                    return doc
                pdf_u = f"https://arxiv.org/pdf/{clean_id}.pdf"
                tried_urls.add(pdf_u)
                doc = await self._fetch_url_as_doc(client, pdf_u, origin_prefix="arxiv")
                if doc is not None:
                    return doc

            if hit.pmcid:
                doc = await self._fetch_europepmc_xml(client, hit.pmcid)
                if doc is not None:
                    return doc

            # Try all candidate URLs + oa_pdf_url + open landing URL
            url_queue: List[str] = []
            for u in [*hit.candidate_urls, hit.oa_pdf_url, hit.url]:
                if not u:
                    continue
                cu = u.strip().split("#", 1)[0].strip()
                if not cu.startswith(("http://", "https://")) or cu in tried_urls or cu in url_queue:
                    continue
                # Skip OpenAlex API entity URLs (not article pages)
                if cu.startswith("https://openalex.org/W"):
                    continue
                url_queue.append(cu)

            for u in url_queue[:5]:
                tried_urls.add(u)
                doc = await self._fetch_url_as_doc(client, u, origin_prefix="oa")
                if doc is not None:
                    return doc

            # DOI-based free OA + optional authorized publisher TDM resolution
            if hit.doi:
                doc = await self._resolve_doi_legal_fulltext(client, hit.doi, tried_urls)
                if doc is not None:
                    return doc

        fallback = f"# Abstract\n\n{hit.raw_text}".strip()
        return FetchedDocument(
            raw_markdown=fallback,
            reading_depth=ReadingDepth.ABSTRACT_ONLY,
            origin="abstract_fallback",
            content_hash=canonical_hash(fallback),
        )


@dataclass
class _LogicalSection:
    heading_path: str
    section_role: SectionRole
    body: str
    char_start: int


class StructureAwareChunker:
    """Two-stage scientific chunker: heading hierarchy -> paragraph/table/equation-safe overlapping chunks."""

    def __init__(self, target_tokens: int = 550, overlap_tokens: int = 60, max_chunks_per_doc: int = 80) -> None:
        self.target_tokens = max(120, target_tokens)
        self.overlap_tokens = max(0, min(overlap_tokens, target_tokens // 3))
        self.max_chunks_per_doc = max_chunks_per_doc

    def _split_into_sections(self, markdown_text: str) -> List[_LogicalSection]:
        heading_re = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
        sections: List[_LogicalSection] = []
        heading_stack: List[Tuple[int, str]] = []
        buf: List[str] = []
        cur_start = 0
        offset = 0

        def _flush() -> None:
            body = "\n".join(buf).strip()
            if not body:
                return
            path = " > ".join(h for _, h in heading_stack) or "Document"
            leaf = heading_stack[-1][1] if heading_stack else ""
            role = classify_section_role(leaf or path)
            sections.append(
                _LogicalSection(
                    heading_path=path,
                    section_role=role,
                    body=body,
                    char_start=cur_start,
                )
            )

        for line in markdown_text.splitlines():
            m = heading_re.match(line)
            if m:
                _flush()
                buf = []
                level = len(m.group(1))
                title = m.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                cur_start = offset
            else:
                buf.append(line)
            offset += len(line) + 1
        _flush()

        if not sections and markdown_text.strip():
            sections.append(
                _LogicalSection(
                    heading_path="Abstract",
                    section_role=SectionRole.ABSTRACT,
                    body=markdown_text.strip(),
                    char_start=0,
                )
            )
        return sections

    @staticmethod
    def _split_long_paragraph(paragraph: str, max_tokens: int) -> List[str]:
        if estimate_tokens(paragraph) <= max_tokens:
            return [paragraph]
        sentences = re.split(r"(?<=[.!?。！？])\s+", paragraph)
        parts: List[str] = []
        cur: List[str] = []
        cur_toks = 0
        for sent in sentences:
            st = estimate_tokens(sent)
            if cur and cur_toks + st > max_tokens:
                parts.append(" ".join(cur).strip())
                cur = [sent]
                cur_toks = st
            else:
                cur.append(sent)
                cur_toks += st
        if cur:
            parts.append(" ".join(cur).strip())
        # Fallback if a single giant sentence still exceeds limit
        final: List[str] = []
        for p in parts:
            if estimate_tokens(p) <= max_tokens * 1.4:
                final.append(p)
            else:
                step = max(200, max_tokens * 3)
                for i in range(0, len(p), step):
                    final.append(p[i : i + step].strip())
        return [x for x in final if x]

    def chunk(self, source_id: str, markdown_text: str) -> List[DocumentChunk]:
        sections = self._split_into_sections(markdown_text)
        chunks: List[DocumentChunk] = []
        seq = 0

        for sec in sections:
            raw_paras = [p.strip() for p in re.split(r"\n{2,}", sec.body) if p.strip()]
            units: List[str] = []
            for p in raw_paras:
                # Preserve tables and block equations as atomic units where reasonable
                if p.startswith("|") or "$$" in p:
                    units.append(p)
                else:
                    units.extend(self._split_long_paragraph(p, self.target_tokens))

            cur_units: List[str] = []
            cur_tokens = 0
            local_offset = sec.char_start

            def _emit(block_units: List[str]) -> None:
                nonlocal seq, local_offset
                if not block_units or seq >= self.max_chunks_per_doc:
                    return
                text = "\n\n".join(block_units).strip()
                if not text:
                    return
                seq += 1
                has_table = bool(re.search(r"(?m)^\|.+\|$", text))
                has_eq = bool("$$" in text or re.search(r"\\(frac|sum|int|alpha|beta|sigma|partial)", text))
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"chk_{source_id}_{seq:03d}",
                        source_id=source_id,
                        section_role=sec.section_role,
                        heading_path=sec.heading_path,
                        order_index=seq - 1,
                        text=text,
                        token_estimate=estimate_tokens(text),
                        char_start=local_offset,
                        char_end=local_offset + len(text),
                        has_table=has_table,
                        has_equation=has_eq,
                        content_hash=canonical_hash(text),
                    )
                )
                local_offset += len(text) + 2

            for unit in units:
                if seq >= self.max_chunks_per_doc:
                    break
                ut = estimate_tokens(unit)
                if cur_units and cur_tokens + ut > self.target_tokens:
                    _emit(cur_units)
                    # Carry small trailing overlap within the same section
                    overlap: List[str] = []
                    ov_toks = 0
                    for prev in reversed(cur_units):
                        pt = estimate_tokens(prev)
                        if ov_toks + pt <= self.overlap_tokens:
                            overlap.insert(0, prev)
                            ov_toks += pt
                        else:
                            break
                    cur_units = [*overlap, unit]
                    cur_tokens = ov_toks + ut
                else:
                    cur_units.append(unit)
                    cur_tokens += ut
            if cur_units and seq < self.max_chunks_per_doc:
                _emit(cur_units)

        return chunks
