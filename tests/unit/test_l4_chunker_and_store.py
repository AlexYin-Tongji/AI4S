"""Unit tests for L4.0 DocumentFetcher, StructureAwareChunker, and InformationStore."""

from __future__ import annotations

from pathlib import Path

import pytest

from rsi.anchor import AnchorViolationError, PermissionDeniedError
from rsi.anchor.math_engine import compute_universal_literature_ess
from rsi.kb import KnowledgeBase
from rsi.kb.info import (
    BANNED_TAG,
    AtomicClaim,
    DocumentFetcher,
    InfoSource,
    RawSearchHit,
    StructureAwareChunker,
    classify_section_role,
    parse_europepmc_xml_to_markdown,
    strip_html_to_markdown,
)
from rsi.types import (
    CallerContext,
    ClaimType,
    EffectSign,
    ModuleRole,
    ReadingDepth,
    SectionRole,
    SourceTier,
    StudyDesign,
    VerificationStatus,
)


def _ctx_m0() -> CallerContext:
    return CallerContext(role=ModuleRole.M0)


def test_classify_section_role_bilingual_cross_disciplinary() -> None:
    assert classify_section_role("Abstract") == SectionRole.ABSTRACT
    assert classify_section_role("1. Introduction") == SectionRole.INTRODUCTION
    assert classify_section_role("2. Related Work & Background") == SectionRole.BACKGROUND
    assert classify_section_role("3.2 Materials and Methods") == SectionRole.METHODOLOGY
    assert classify_section_role("4. Experimental Setup and Datasets") == SectionRole.EXPERIMENTAL_SETUP
    assert classify_section_role("5.1 Ablation Results") == SectionRole.RESULTS
    assert classify_section_role("6. Discussion") == SectionRole.DISCUSSION
    assert classify_section_role("7. Limitations and Threats to Validity") == SectionRole.LIMITATIONS
    assert classify_section_role("研究局限与不足") == SectionRole.LIMITATIONS
    assert classify_section_role("实验结果与分析") == SectionRole.RESULTS


def test_html_and_europepmc_xml_conversion() -> None:
    html = """
    <html><body>
      <nav>menu</nav>
      <h1>1. Introduction</h1>
      <p>Solid-state electrolytes face dendrite growth at high current density.</p>
      <h2>2. Results</h2>
      <table><tr><td>Alloy</td><td>0.85</td></tr></table>
      <h2>3. Limitations</h2>
      <p>Cycling above 60C degrades interfacial stability.</p>
    </body></html>
    """
    md = strip_html_to_markdown(html)
    assert "# 1. Introduction" in md
    assert "## 2. Results" in md
    assert "| Alloy | 0.85 |" in md
    assert "menu" not in md

    xml = """
    <article>
      <front><article-meta><abstract><p>Clinical cohort summary.</p></abstract></article-meta></front>
      <body>
        <sec><title>Methods</title><p>Double-blind randomized trial (N=420).</p></sec>
        <sec><title>Limitations</title><p>Single-center cohort limits external validity.</p></sec>
      </body>
    </article>
    """
    xml_md = parse_europepmc_xml_to_markdown(xml)
    assert "# Abstract" in xml_md
    assert "# Methods" in xml_md
    assert "# Limitations" in xml_md
    assert "Double-blind randomized trial" in xml_md


def test_structure_aware_chunker_preserves_hierarchy_tables_and_equations() -> None:
    sample_md = """# Abstract

We study thermal runaway propagation in lithium-ion battery packs under fast charging.

# 3. Methodology

Heat generation follows Joule heating with Arrhenius side-reactions:

$$Q_{gen} = I^2 R_{int} + A \\exp(-E_a / R T)$$

## 3.2 Experimental Setup

Cells were cycled from 1C to 4C in an adiabatic calorimeter.

# 4. Results

| C-Rate | Peak Temp (C) | Runaway Onset (s) |
| --- | --- | --- |
| 2C | 64.2 | None |
| 4C | 148.5 | 412 |

# 5. Limitations

Our thermal model assumes uniform radial conductivity and ignores aging-induced lithium plating.
"""
    chunker = StructureAwareChunker(target_tokens=160, overlap_tokens=20)
    chunks = chunker.chunk("src_test01", sample_md)
    assert len(chunks) >= 5
    roles = [c.section_role for c in chunks]
    assert SectionRole.ABSTRACT in roles
    assert SectionRole.METHODOLOGY in roles
    assert SectionRole.EXPERIMENTAL_SETUP in roles
    assert SectionRole.RESULTS in roles
    assert SectionRole.LIMITATIONS in roles

    method_chunk = next(c for c in chunks if c.section_role == SectionRole.METHODOLOGY)
    assert method_chunk.has_equation is True
    setup_chunk = next(c for c in chunks if c.section_role == SectionRole.EXPERIMENTAL_SETUP)
    assert "3. Methodology > 3.2 Experimental Setup" == setup_chunk.heading_path
    results_chunk = next(c for c in chunks if c.section_role == SectionRole.RESULTS)
    assert results_chunk.has_table is True
    assert all(c.content_hash for c in chunks)


@pytest.mark.asyncio
async def test_document_fetcher_local_markdown_and_fallback(tmp_path: Path) -> None:
    local_md = tmp_path / "catalyst_note.md"
    local_md.write_text(
        "# Abstract\n\nCopper-zinc catalysts boost CO2 electroreduction selectivity.\n\n"
        "# Limitations\n\nFaradaic efficiency drops after 12 hours due to surface reconstruction.\n" * 4,
        encoding="utf-8",
    )
    fetcher = DocumentFetcher(online=False)
    hit_local = RawSearchHit(
        provider="local_corpus",
        title="Catalyst Note",
        local_path=str(local_md),
        raw_text="short preview",
    )
    doc = await fetcher.fetch(hit_local, fetch_full_text=True)
    assert doc.reading_depth == ReadingDepth.FULL_TEXT_CHUNKED
    assert doc.origin == "local_file"
    assert "surface reconstruction" in doc.raw_markdown

    hit_abs = RawSearchHit(provider="openalex", title="Abstract Only Study", raw_text="Just an abstract.")
    doc_abs = await fetcher.fetch(hit_abs, fetch_full_text=True)
    assert doc_abs.reading_depth == ReadingDepth.ABSTRACT_ONLY
    assert doc_abs.origin == "abstract_fallback"


from rsi.kb.info.chunker import parse_elsevier_xml_to_markdown
from rsi.kb.info.connectors import _extract_arxiv_id_from_url, _extract_doi_from_url, _prioritize_candidate_urls
from rsi.kb.info.pdf_parser import detect_available_pdf_backends, parse_pdf_bytes_to_markdown


def test_url_metadata_extraction_and_elsevier_xml_parser() -> None:
    assert _extract_arxiv_id_from_url("https://arxiv.org/pdf/2309.15291.pdf") == "2309.15291"
    assert _extract_arxiv_id_from_url("http://arxiv.org/abs/2502.07070v1") == "2502.07070v1"
    assert _extract_doi_from_url("https://www.nature.com/articles/s41467-025-58818-y?draft=marketing#1") == "10.1038/s41467-025-58818-y"
    ordered = _prioritize_candidate_urls([
        "https://www.sciencedirect.com/science/article/pii/S123",
        "https://arxiv.org/pdf/2309.15291.pdf",
        "https://europepmc.org/article/PMC/PMC12345",
    ])
    assert ordered[0] == "https://arxiv.org/pdf/2309.15291.pdf"
    assert ordered[1] == "https://europepmc.org/article/PMC/PMC12345"

    els_xml = """
    <full-text-retrieval-response>
      <originalText>
        <section>
          <section-title>1. Introduction</section-title>
          <para>Fast charging induces lithium plating on graphite anodes at low temperatures.</para>
        </section>
      </originalText>
    </full-text-retrieval-response>
    """
    md = parse_elsevier_xml_to_markdown(els_xml)
    assert "## 1. Introduction" in md
    assert "lithium plating" in md


def test_pdf_parser_backend_detection_and_graceful_empty_handling() -> None:
    backends = detect_available_pdf_backends()
    assert "pymupdf4llm" in backends
    assert "pypdf" in backends
    empty_res = parse_pdf_bytes_to_markdown(b"")
    assert empty_res.markdown == ""
    assert empty_res.backend_used == "none"
    bad_res = parse_pdf_bytes_to_markdown(b"not a valid pdf")
    assert bad_res.markdown == ""

    # Generate a real multi-section PDF in memory and verify pymupdf4llm parses it cleanly
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "1. Introduction", fontsize=16)
    page.insert_text(
        (72, 100),
        "Fast charging induces lithium plating on graphite anodes at low ambient temperature.",
        fontsize=11,
    )
    page.insert_text((72, 140), "2. Limitations", fontsize=16)
    page.insert_text(
        (72, 168),
        "Single-cell tests omit pack-level thermal gradients across cold climates.",
        fontsize=11,
    )
    pdf_bytes = doc.tobytes()
    doc.close()

    res = parse_pdf_bytes_to_markdown(pdf_bytes, backend="auto")
    assert res.backend_used == "pymupdf4llm"
    assert res.page_count == 1
    assert "lithium plating" in res.markdown
    assert "Limitations" in res.markdown


def test_document_archive_stores_markdown_in_sqlite_and_original_file(tmp_path: Path) -> None:
    kb = KnowledgeBase("proj_doc_archive", tmp_path / "proj_doc_archive")
    ctx = _ctx_m0()
    src = InfoSource(
        title="Archived Full-Text Study",
        pub_year=2025,
        source_tier=SourceTier.PEER_REVIEWED,
        study_design=StudyDesign.CONTROLLED_EXPERIMENT,
        reading_depth=ReadingDepth.FULL_TEXT_CHUNKED,
        quarantine_verified=True,
    )
    fake_pdf = b"%PDF-1.4\nfake archived pdf bytes\n"
    ingested = kb.info.store.ingest_source_bundle(
        ctx=ctx,
        source=src,
        raw_markdown="# Abstract\n\nFull markdown stored inside SQLite and documents/.",
        original_bytes=fake_pdf,
        original_ext=".pdf",
        original_mime="application/pdf",
        fulltext_origin="arxiv_pdf",
        current_year=2026,
    )
    archive = kb.info.get_document_archive(ctx, ingested.source_id)
    assert archive is not None
    assert "Full markdown stored inside SQLite" in archive["full_markdown"]
    assert archive["fulltext_origin"] == "arxiv_pdf"
    assert archive["original_mime"] == "application/pdf"
    assert archive["original_sha256"].startswith("sha256:")
    assert Path(archive["original_abs_path"]).read_bytes() == fake_pdf


def test_information_store_ingest_camel_ess_citations_and_vault(tmp_path: Path) -> None:
    kb = KnowledgeBase("proj_l4_store", tmp_path / "proj_l4_store")
    ctx_m0 = _ctx_m0()
    ctx_m2 = CallerContext(role=ModuleRole.M2)

    # 1. Unquarantined ingestion must be blocked by CaMeL
    unverified_src = InfoSource(
        source_id="src_bad",
        title="Untrusted Injection Paper",
        pub_year=2025,
        quarantine_verified=False,
    )
    with pytest.raises(AnchorViolationError):
        kb.info.store.ingest_source_bundle(ctx_m0, unverified_src)

    # 2. Unauthorized module role (M2) cannot write to L4
    good_src_1 = InfoSource(
        source_id="src_foundational",
        title="Foundational Mechanism of Solid Electrolyte Interphase",
        pub_year=2024,
        doi="10.1038/s41563-024-00001-1",
        source_tier=SourceTier.PEER_REVIEWED,
        study_design=StudyDesign.CONTROLLED_EXPERIMENT,
        reading_depth=ReadingDepth.FULL_TEXT_CHUNKED,
        sample_size=120,
        quarantine_verified=True,
        claims=[
            AtomicClaim(
                claim_id="clm_sei_01",
                source_id="src_foundational",
                chunk_id="chk_src_foundational_002",
                section_role=SectionRole.RESULTS,
                claim_type=ClaimType.CAUSAL_MECHANISM,
                subject="fluorinated electrolyte",
                predicate="stabilizes",
                obj="SEI layer",
                statement="Fluorinated electrolyte reduces SEI fracture rate by 42%.",
                effect_direction=EffectSign.POSITIVE,
                verbatim_quote="SEI fracture rate decreased by 42% across 500 cycles.",
                quantitative_value=0.42,
                quantitative_unit="ratio",
                extracted_entities=["fluorinated electrolyte", "SEI layer"],
            )
        ],
    )
    with pytest.raises(PermissionDeniedError):
        kb.info.store.ingest_source_bundle(ctx_m2, good_src_1)

    # 3. Valid ingestion persists raw Markdown, chunks, chunk-anchored claims, and computes ESS
    md_text = "# Abstract\n\nIntro text.\n\n# Results\n\nSEI fracture rate decreased by 42% across 500 cycles."
    chunks_1 = StructureAwareChunker().chunk("src_foundational", md_text)
    ingested_1 = kb.info.store.ingest_source_bundle(
        ctx_m0, good_src_1, chunks=chunks_1, raw_markdown=md_text, current_year=2026
    )
    assert ingested_1.raw_doc_path == "documents/src_foundational.md"
    assert (kb.project_dir / ingested_1.raw_doc_path).is_file()
    assert ingested_1.ess_single > 0.8

    # Full-text controlled experiment must outweigh abstract-only survey
    _, _, _, ess_ctrl = compute_universal_literature_ess(
        SourceTier.PEER_REVIEWED, StudyDesign.CONTROLLED_EXPERIMENT, ReadingDepth.FULL_TEXT_CHUNKED, 2025, 2026
    )
    _, _, _, ess_abs = compute_universal_literature_ess(
        SourceTier.GREY_LITERATURE, StudyDesign.SURVEY_REVIEW_OPINION, ReadingDepth.ABSTRACT_ONLY, 2025, 2026
    )
    assert ess_ctrl > ess_abs * 2.5

    # 4. Ingest citing paper -> internal citation edge auto-resolves
    citing_src = InfoSource(
        source_id="src_followup",
        title="High-Temperature Failure of Fluorinated SEI",
        pub_year=2025,
        doi="10.1038/s41563-025-00002-2",
        source_tier=SourceTier.PEER_REVIEWED,
        study_design=StudyDesign.OBSERVATIONAL_EMPIRICAL,
        reading_depth=ReadingDepth.ABSTRACT_ONLY,
        references_ids=["10.1038/s41563-024-00001-1"],
        quarantine_verified=True,
        verification_status=VerificationStatus.VERIFIED,
    )
    kb.info.store.ingest_source_bundle(ctx_m0, citing_src, current_year=2026)

    nb_foundational = kb.info.get_citation_neighborhood(ctx_m0, "src_foundational")
    assert len(nb_foundational.cited_by) == 1
    assert nb_foundational.cited_by[0].citing_source_id == "src_followup"

    # 5. Human ban excludes source from active listings without deleting audit history
    kb.info.store.tag_source(ctx_m0, "src_followup", BANNED_TAG)
    assert [s.source_id for s in kb.info.list_sources(ctx_m0)] == ["src_foundational"]
    assert len(kb.info.list_sources(ctx_m0, include_banned=True)) == 2
    assert kb.ledger.verify_chain_integrity().ok is True
