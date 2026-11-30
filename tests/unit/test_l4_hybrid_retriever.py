"""Unit tests for L4.1 LocalHashedNGramEmbeddingProvider & Tri-Channel HybridRetriever."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rsi.kb import KnowledgeBase
from rsi.kb.info import (
    BANNED_TAG,
    AtomicClaim,
    InfoSource,
    LocalHashedNGramEmbeddingProvider,
    StructureAwareChunker,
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
)


def _ctx_m0() -> CallerContext:
    return CallerContext(role=ModuleRole.M0)


@pytest.mark.asyncio
async def test_local_embedder_is_deterministic_and_normalized() -> None:
    emb = LocalHashedNGramEmbeddingProvider(dim=256)
    mat = await emb.embed_texts(
        [
            "urban congestion pricing reduces peak traffic delay",
            "congestion pricing lowers peak hour road delay",
            "protein folding thermodynamics in alpha helices",
        ]
    )
    assert mat.shape == (3, 256)
    norms = np.linalg.norm(mat, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    sim_related = float(np.dot(mat[0], mat[1]))
    sim_unrelated = float(np.dot(mat[0], mat[2]))
    assert sim_related > sim_unrelated + 0.25


@pytest.mark.asyncio
async def test_hybrid_retriever_section_filter_multihop_and_claim_types(tmp_path: Path) -> None:
    kb = KnowledgeBase("proj_l4_ret", tmp_path / "proj_l4_ret")
    ctx = _ctx_m0()
    chunker = StructureAwareChunker(target_tokens=200)

    # Paper 1 (Economics / Transportation)
    md1 = (
        "# Abstract\n\nStockholm congestion pricing reduced peak-hour travel delay by 22%.\n\n"
        "# Results\n\nTravel time dropped sharply on arterial corridors after cordon toll launch.\n\n"
        "# Limitations\n\nLow-income suburban commuters faced disproportionate welfare burden without transit subsidies."
    )
    chunks1 = chunker.chunk("src_econ_1", md1)
    lim_chunk_1 = next(c for c in chunks1 if c.section_role == SectionRole.LIMITATIONS)
    res_chunk_1 = next(c for c in chunks1 if c.section_role == SectionRole.RESULTS)
    src1 = InfoSource(
        source_id="src_econ_1",
        title="Stockholm Congestion Pricing Empirical Evaluation",
        pub_year=2024,
        doi="10.1257/aer.2024.001",
        source_tier=SourceTier.PEER_REVIEWED,
        study_design=StudyDesign.QUASI_EXPERIMENTAL,
        reading_depth=ReadingDepth.FULL_TEXT_CHUNKED,
        quarantine_verified=True,
        claims=[
            AtomicClaim(
                claim_id="clm_econ_res",
                source_id="src_econ_1",
                chunk_id=res_chunk_1.chunk_id,
                section_role=SectionRole.RESULTS,
                claim_type=ClaimType.CAUSAL_MECHANISM,
                subject="congestion pricing",
                predicate="reduces",
                obj="peak-hour travel delay",
                statement="Cordon congestion pricing reduces peak-hour travel delay by 22%.",
                effect_direction=EffectSign.NEGATIVE,
                extracted_entities=["congestion pricing", "peak-hour travel delay"],
            ),
            AtomicClaim(
                claim_id="clm_econ_lim",
                source_id="src_econ_1",
                chunk_id=lim_chunk_1.chunk_id,
                section_role=SectionRole.LIMITATIONS,
                claim_type=ClaimType.FAILURE_MODE,
                subject="congestion pricing",
                predicate="increases",
                obj="low-income welfare burden",
                statement="Without transit subsidies, low-income suburban commuters bear higher welfare burden.",
                effect_direction=EffectSign.POSITIVE,
                extracted_entities=["congestion pricing", "low-income welfare burden", "transit subsidies"],
            ),
        ],
    )
    kb.info.store.ingest_source_bundle(ctx, src1, chunks=chunks1, raw_markdown=md1, current_year=2026)

    # Paper 2 (Biology — totally different discipline to verify clean separation)
    md2 = (
        "# Abstract\n\nCRISPR base editing corrects point mutations in hematopoietic stem cells.\n\n"
        "# Limitations\n\nOff-target deamination remains non-negligible in GC-rich promoters."
    )
    chunks2 = chunker.chunk("src_bio_1", md2)
    src2 = InfoSource(
        source_id="src_bio_1",
        title="Precision CRISPR Base Editing in Stem Cells",
        pub_year=2025,
        source_tier=SourceTier.PEER_REVIEWED,
        study_design=StudyDesign.CONTROLLED_EXPERIMENT,
        reading_depth=ReadingDepth.FULL_TEXT_CHUNKED,
        quarantine_verified=True,
        claims=[
            AtomicClaim(
                claim_id="clm_bio_1",
                source_id="src_bio_1",
                chunk_id=chunks2[0].chunk_id,
                section_role=SectionRole.RESULTS,
                claim_type=ClaimType.EMPIRICAL_FINDING,
                subject="CRISPR base editing",
                predicate="corrects",
                obj="hematopoietic point mutations",
                statement="Base editing achieved 89% correction efficiency.",
                extracted_entities=["CRISPR base editing", "hematopoietic stem cells"],
            )
        ],
    )
    kb.info.store.ingest_source_bundle(ctx, src2, chunks=chunks2, raw_markdown=md2, current_year=2026)

    # 1. Section-filtered chunk retrieval: only LIMITATIONS chunks returned, economics ranked #1
    lim_hits = await kb.info.retrieve_chunks(
        ctx,
        query="welfare burden transit subsidies commuters",
        top_k=5,
        section_roles=[SectionRole.LIMITATIONS],
    )
    assert len(lim_hits) == 2
    assert all(r.chunk.section_role == SectionRole.LIMITATIONS for r in lim_hits)
    assert lim_hits[0].source.source_id == "src_econ_1"
    assert {"bm25", "dense", "ppr", "rrf", "quality_bonus"} <= set(lim_hits[0].score_breakdown.keys())

    # 2. Claim-type filtered retrieval
    fail_claims = await kb.info.retrieve_claims(
        ctx,
        query="congestion pricing equity burden",
        top_k=5,
        claim_types=[ClaimType.FAILURE_MODE],
    )
    assert len(fail_claims) == 1
    assert fail_claims[0].claim.claim_id == "clm_econ_lim"

    # 3. Banning a source hides its chunks and claims from retrieval
    kb.info.store.tag_source(ctx, "src_bio_1", BANNED_TAG)
    bio_hits = await kb.info.retrieve_chunks(ctx, query="CRISPR base editing stem cells", top_k=5)
    assert all(r.source.source_id != "src_bio_1" for r in bio_hits)
