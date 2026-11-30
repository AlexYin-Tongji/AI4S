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


def extract_pdf_bytes_to_markdown(pdf_bytes: bytes, max_chars: int = 120_000) -> str:
    """Extract readable section-annotated Markdown from PDF bytes via pypdf."""
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
    except Exception:
        return ""

    lines: List[str] = []
    total_chars = 0
    for page in reader.pages:
        try:
            page_text = page.extract_text() or ""
        except Exception:
            continue
        for raw_ln in page_text.splitlines():
            ln = re.sub(r"[ \t]+", " ", raw_ln).strip()
            if not ln:
                if lines and lines[-1] != "":
                    lines.append("")
                continue
            if _PDF_HEADING_RE.match(ln) and len(ln) <= 95:
                lines.append(f"\n## {ln}\n")
            else:
                lines.append(ln)
            total_chars += len(ln) + 1
            if total_chars >= max_chars:
                break
        if total_chars >= max_chars:
            break
    return "\n".join(lines)[:max_chars].strip()


@dataclass(frozen=True)
class FetchedDocument:
    raw_markdown: str
    reading_depth: ReadingDepth
    origin: str
    content_hash: str


class DocumentFetcher:
    """Downloads or loads full-text scientific documents with strict byte/timeout bounds."""

    def __init__(
        self,
        online: bool = True,
        timeout_seconds: float = 15.0,
        max_bytes: int = 8_000_000,
        max_chars: int = 120_000,
    ) -> None:
        self.online = online
        self.timeout_seconds = timeout_seconds
        self.max_bytes = max_bytes
        self.max_chars = max_chars

    async def fetch(self, hit: RawSearchHit, fetch_full_text: bool = True) -> FetchedDocument:
        # 1. Local file path
        if hit.local_path:
            p = Path(hit.local_path)
            if p.is_file():
                if p.suffix.lower() == ".pdf":
                    md = extract_pdf_bytes_to_markdown(p.read_bytes()[: self.max_bytes], max_chars=self.max_chars)
                else:
                    md = p.read_text(encoding="utf-8", errors="ignore")[: self.max_chars]
                if len(md.strip()) >= 40:
                    return FetchedDocument(
                        raw_markdown=md,
                        reading_depth=ReadingDepth.FULL_TEXT_CHUNKED,
                        origin="local_file",
                        content_hash=canonical_hash(md),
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

        # 3. Online full-text waterfall: arXiv HTML -> Europe PMC XML -> OA PDF/HTML
        async with httpx.AsyncClient(
            timeout=self.timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": "Scientific-RSI-L4/3.0"},
        ) as client:
            if hit.arxiv_id:
                clean_id = hit.arxiv_id.strip().removeprefix("arXiv:").removeprefix("arxiv:")
                try:
                    resp = await client.get(f"https://arxiv.org/html/{clean_id}")
                    if resp.status_code == 200 and "html" in (resp.headers.get("content-type") or "").lower():
                        md = strip_html_to_markdown(
                            resp.content[: self.max_bytes].decode("utf-8", errors="ignore"),
                            max_chars=self.max_chars,
                        )
                        if len(md) >= 800:
                            return FetchedDocument(
                                raw_markdown=md,
                                reading_depth=ReadingDepth.FULL_TEXT_CHUNKED,
                                origin="arxiv_html",
                                content_hash=canonical_hash(md),
                            )
                except httpx.HTTPError:
                    pass

            if hit.pmcid:
                pmcid = hit.pmcid.strip().upper()
                try:
                    resp = await client.get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML")
                    if resp.status_code == 200:
                        md = parse_europepmc_xml_to_markdown(
                            resp.content[: self.max_bytes].decode("utf-8", errors="ignore"),
                            max_chars=self.max_chars,
                        )
                        if len(md) >= 800:
                            return FetchedDocument(
                                raw_markdown=md,
                                reading_depth=ReadingDepth.FULL_TEXT_CHUNKED,
                                origin="europepmc_xml",
                                content_hash=canonical_hash(md),
                            )
                except httpx.HTTPError:
                    pass

            if hit.oa_pdf_url:
                try:
                    resp = await client.get(hit.oa_pdf_url)
                    if resp.status_code == 200:
                        ctype = (resp.headers.get("content-type") or "").lower()
                        payload = resp.content[: self.max_bytes]
                        if "pdf" in ctype or hit.oa_pdf_url.lower().endswith(".pdf"):
                            md = extract_pdf_bytes_to_markdown(payload, max_chars=self.max_chars)
                            origin = "oa_pdf"
                        elif "html" in ctype or "text" in ctype:
                            md = strip_html_to_markdown(payload.decode("utf-8", errors="ignore"), max_chars=self.max_chars)
                            origin = "oa_html"
                        else:
                            md, origin = "", ""
                        if len(md) >= 800:
                            return FetchedDocument(
                                raw_markdown=md,
                                reading_depth=ReadingDepth.FULL_TEXT_CHUNKED,
                                origin=origin,
                                content_hash=canonical_hash(md),
                            )
                except httpx.HTTPError:
                    pass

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
