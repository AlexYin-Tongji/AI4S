"""Pluggable Scientific PDF-to-Markdown Parser (PyMuPDF4LLM + Layout GNN / optional Docling / Marker / pypdf).

Default production backend is ``pymupdf4llm`` (powered by MuPDF + ONNX layout GNN), which handles:
- Multi-column scientific paper reading order (no column interleaving)
- Visual font-hierarchy Markdown headings (# / ## / ###)
- Structured Markdown pipe tables
- Running header/footer cleanup

Optional heavy AI/OCR backends (``docling`` for TableFormer/OCR, ``marker`` for GPU Surya/LaTeX math)
can be enabled via ``RSI_PDF_PARSER=docling`` or ``RSI_PDF_PARSER=marker`` after installing the
corresponding optional extra (``pdf-docling`` / ``pdf-marker``), with automatic graceful fallback to
``pymupdf4llm`` -> ``pypdf``.
"""

from __future__ import annotations

import importlib.util
import io
import logging
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal

logger = logging.getLogger(__name__)

PDFParserBackend = Literal["auto", "pymupdf4llm", "docling", "marker", "pypdf"]

_PDF_HEADING_RE = re.compile(
    r"^(?:(?:\d+(?:\.\d+){0,2}|[IVXLC]+)\.?\s+[A-Z\u4e00-\u9fff][^\n]{2,90}|"
    r"(?:Abstract|Introduction|Related Work|Background|Methods?|Methodology|Experiments?|"
    r"Experimental Setup|Results?|Discussion|Limitations?|Conclusion|References|Appendix|"
    r"摘要|引言|相关工作|研究方法|实验设置|实验结果|讨论|局限性|结论))$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PDFParseResult:
    markdown: str
    backend_used: str
    page_count: int = 0


def detect_available_pdf_backends() -> List[str]:
    """Return installed PDF parser backends in descending capability order."""
    available: List[str] = []
    if importlib.util.find_spec("docling") is not None:
        available.append("docling")
    if importlib.util.find_spec("marker") is not None:
        available.append("marker")
    if importlib.util.find_spec("pymupdf4llm") is not None and importlib.util.find_spec("pymupdf") is not None:
        available.append("pymupdf4llm")
    if importlib.util.find_spec("pypdf") is not None:
        available.append("pypdf")
    return available


def _clean_markdown_output(text: str, max_chars: int) -> str:
    """Normalize excessive blank lines and annotate unformatted standalone section headings."""
    out_lines: List[str] = []
    blank_streak = 0
    for raw_ln in text.splitlines():
        ln = raw_ln.rstrip()
        if not ln.strip():
            blank_streak += 1
            if blank_streak <= 1 and out_lines:
                out_lines.append("")
            continue
        blank_streak = 0
        stripped = ln.strip()
        # Clean HTML underline/emphasis wrappers inside Markdown headings emitted by pymupdf4llm
        if stripped.startswith("#"):
            h_match = re.match(r"^(#{1,6})\s+(.*)$", stripped)
            if h_match:
                h_body = re.sub(r"</?(?:u|b|i|strong|em|span)[^>]*>", "", h_match.group(2), flags=re.IGNORECASE)
                h_body = re.sub(r"^\*{1,2}(.+?)\*{1,2}$", r"\1", h_body.strip()).strip()
                out_lines.append(f"{h_match.group(1)} {h_body}")
                continue
        # Promote bold-only standard section headings (e.g. **1. Introduction** or **Abstract**)
        bold_match = re.fullmatch(r"\*\*([^*]{2,95})\*\*", stripped)
        if bold_match and _PDF_HEADING_RE.match(bold_match.group(1).strip()):
            out_lines.append(f"## {bold_match.group(1).strip()}")
        elif not stripped.startswith(("#", "|", "-", "*", ">", "`")) and _PDF_HEADING_RE.match(stripped) and len(stripped) <= 95:
            out_lines.append(f"## {stripped}")
        else:
            out_lines.append(ln)
    return "\n".join(out_lines)[:max_chars].strip()


def _parse_with_pymupdf4llm(pdf_bytes: bytes, max_chars: int) -> PDFParseResult:
    """Layout-aware scientific PDF -> Markdown via PyMuPDF4LLM (multi-column + headings + tables)."""
    # Import pymupdf.layout before pymupdf4llm when available so GNN layout analysis is active
    try:
        import pymupdf.layout  # type: ignore[import-untyped]  # noqa: F401
    except Exception:
        pass
    import pymupdf  # type: ignore[import-untyped]
    import pymupdf4llm  # type: ignore[import-untyped]

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        page_count = len(doc)
        try:
            raw_md = pymupdf4llm.to_markdown(
                doc,
                ignore_images=True,
                show_progress=False,
            )
        except TypeError:
            raw_md = pymupdf4llm.to_markdown(doc)
    md = _clean_markdown_output(str(raw_md or ""), max_chars=max_chars)
    return PDFParseResult(markdown=md, backend_used="pymupdf4llm", page_count=page_count)


def _parse_with_docling(pdf_bytes: bytes, max_chars: int) -> PDFParseResult:
    """AI layout + TableFormer + OCR scientific PDF -> Markdown via IBM Docling."""
    from docling.document_converter import DocumentConverter  # type: ignore[import-untyped]

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=True) as tmp:
        tmp.write(pdf_bytes)
        tmp.flush()
        converter = DocumentConverter()
        conv_res = converter.convert(Path(tmp.name))
        raw_md = conv_res.document.export_to_markdown()
        pages = len(getattr(conv_res.document, "pages", {}) or {})
    md = _clean_markdown_output(str(raw_md or ""), max_chars=max_chars)
    return PDFParseResult(markdown=md, backend_used="docling", page_count=pages)


def _parse_with_marker(pdf_bytes: bytes, max_chars: int) -> PDFParseResult:
    """GPU Surya OCR + LaTeX equation scientific PDF -> Markdown via Marker."""
    from marker.converters.pdf import PdfConverter  # type: ignore[import-untyped]
    from marker.models import create_model_dict  # type: ignore[import-untyped]
    from marker.output import text_from_rendered  # type: ignore[import-untyped]

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=True) as tmp:
        tmp.write(pdf_bytes)
        tmp.flush()
        converter = PdfConverter(artifact_dict=create_model_dict())
        rendered = converter(tmp.name)
        raw_md, _, _ = text_from_rendered(rendered)
    md = _clean_markdown_output(str(raw_md or ""), max_chars=max_chars)
    return PDFParseResult(markdown=md, backend_used="marker", page_count=0)


def _parse_with_pypdf(pdf_bytes: bytes, max_chars: int) -> PDFParseResult:
    """Lightweight pure-Python fallback via pypdf."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(pdf_bytes))
    page_count = len(reader.pages)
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
    md = "\n".join(lines)[:max_chars].strip()
    return PDFParseResult(markdown=md, backend_used="pypdf", page_count=page_count)


def parse_pdf_bytes_to_markdown(
    pdf_bytes: bytes,
    max_chars: int = 120_000,
    backend: PDFParserBackend = "auto",
) -> PDFParseResult:
    """Parse PDF bytes into structured scientific Markdown using the best configured backend."""
    if not pdf_bytes:
        return PDFParseResult(markdown="", backend_used="none", page_count=0)

    if backend == "auto":
        # Fast, high-accuracy layout-aware pymupdf4llm first; graceful pypdf fallback
        order: List[str] = ["pymupdf4llm", "pypdf"]
    elif backend == "docling":
        order = ["docling", "pymupdf4llm", "pypdf"]
    elif backend == "marker":
        order = ["marker", "pymupdf4llm", "pypdf"]
    elif backend == "pymupdf4llm":
        order = ["pymupdf4llm", "pypdf"]
    else:
        order = ["pypdf"]

    runners = {
        "pymupdf4llm": _parse_with_pymupdf4llm,
        "docling": _parse_with_docling,
        "marker": _parse_with_marker,
        "pypdf": _parse_with_pypdf,
    }

    last_result = PDFParseResult(markdown="", backend_used="none", page_count=0)
    for name in order:
        fn = runners.get(name)
        if fn is None:
            continue
        try:
            res = fn(pdf_bytes, max_chars)
            if len(res.markdown.strip()) >= 20:
                return res
            last_result = res
        except ImportError:
            continue
        except Exception as exc:
            logger.warning("PDF backend '%s' failed (%s); trying fallback.", name, exc)
            continue
    return last_result
