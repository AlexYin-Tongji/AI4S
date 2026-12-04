"""Unit tests for lossless local directory ingestion (literature + datasets -> SQLite + DataVault)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Sequence

import pytest

from rsi.anchor.citation_verifier import CitationVerifier
from rsi.kb import KnowledgeBase
from rsi.kb.info import (
    MockCorpusConnector,
    MultiSourceRouter,
    build_dataset_profile_markdown,
    scan_local_paths,
)
from rsi.llm.gateway import LLMGateway, PrivilegedLLM, QuarantinedLLM
from rsi.llm.providers import LLMMessage, MockLLMProvider
from rsi.types import CallerContext, ModuleRole


def _extract_chunk_id(text: str) -> str:
    m = re.search(r"\[chunk_id=(chk_[A-Za-z0-9_]+)", text)
    return m.group(1) if m else "chk_fallback_001"


def _build_local_ingest_gateway(force_low_relevance: bool = False) -> tuple[LLMGateway, MockLLMProvider, MockLLMProvider]:
    def p_handler(messages: Sequence[LLMMessage], call_tag: str | None) -> str:
        if call_tag == "l4_topic_cluster_synth":
            return json.dumps(
                {
                    "title": "快充与电池衰减本地语料簇",
                    "summary": "汇集用户本地文献与实测数据集，覆盖充电倍率、内部温升与循环寿命关系。",
                    "consensus_points": ["高倍率快充显著抬升电芯温升并加速容量衰减"],
                    "open_tensions": ["低温析锂与高温副反应的主导边界仍待区分"],
                    "key_claim_ids": [],
                },
                ensure_ascii=False,
            )
        if call_tag == "l4_topic_root_synth":
            return json.dumps(
                {
                    "title": "本地知识库全局景观",
                    "summary": "已整合全部本地文献与实验数据表，形成可直接供因果建模与假设演化使用的证据底座。",
                    "consensus_points": ["充电倍率与温度是容量衰减的核心驱动因素"],
                    "open_tensions": ["脉冲快充在不同温度区间的边界效应尚待验证"],
                    "key_claim_ids": [],
                },
                ensure_ascii=False,
            )
        return "{}"

    def q_handler(messages: Sequence[LLMMessage], call_tag: str | None) -> str:
        user_text = messages[-1].content
        cid = _extract_chunk_id(user_text)
        is_ds = "Local Data Vault" in user_text or "Local empirical dataset" in user_text
        if is_ds:
            return json.dumps(
                {
                    "title": "Battery Fast-Charge Lab Dataset",
                    "pub_year": 2026,
                    "venue": "Local Data Vault",
                    "study_design": "OBSERVATIONAL_EMPIRICAL",
                    "domain_match": 0.10 if force_low_relevance else 0.95,
                    "is_topic_relevant": not force_low_relevance,
                    "sample_size": 4,
                    "abstract_summary": "实测快充倍率、电芯温度与容量衰减率的对照数据集。",
                    "method_summary": "多倍率恒流快充循环实测记录。",
                    "key_results_summary": "从 1C 提高到 4C，峰值温度从 28C 升至 56C，容量衰减率明显上升。",
                    "assumptions": [],
                    "limitations": [],
                    "is_public_dataset": True,
                    "dataset_name": "EV Fast-Charge Degradation Table",
                    "dataset_description": "包含 c_rate、peak_temp_c 与 capacity_fade_pct 的实验数据表。",
                    "dataset_variables": ["c_rate", "peak_temp_c", "capacity_fade_pct"],
                    "claims": [
                        {
                            "chunk_id": cid,
                            "section_role": "RESULTS",
                            "claim_type": "EMPIRICAL_FINDING",
                            "subject": "c_rate",
                            "predicate": "increases",
                            "obj": "capacity_fade_pct",
                            "statement": "实验数据表明充电倍率从 1C 提升至 4C 时电芯峰值温度和容量衰减率同步升高。",
                            "effect_direction": "+",
                            "verbatim_quote": "c_rate | peak_temp_c | capacity_fade_pct",
                            "evidence_loc": "Dataset Profile",
                            "quantitative_value": 4.0,
                            "quantitative_unit": "C",
                            "quantitative_summary": "4C 下衰减显著高于 1C",
                            "regime_conditions": {"ambient_temp": "25C"},
                            "extracted_entities": ["c_rate", "peak_temp_c", "capacity_fade_pct"],
                            "confidence": 0.9,
                        }
                    ],
                    "gap_notes": [],
                },
                ensure_ascii=False,
            )

        return json.dumps(
            {
                "title": "Local Battery Mechanism Paper",
                "pub_year": 2025,
                "venue": "Local Document",
                "study_design": "CONTROLLED_EXPERIMENT",
                "domain_match": 0.10 if force_low_relevance else 0.92,
                "is_topic_relevant": not force_low_relevance,
                "sample_size": 32,
                "abstract_summary": "本地文献分析快充诱发析锂与温升加速衰减的机理。",
                "problem_summary": "阐明快充策略与锂电池寿命衰减的机制。",
                "method_summary": "受控倍率循环与电化学阻抗谱测试。",
                "key_results_summary": "低温高倍率下析锂主导容量损失。",
                "assumptions": ["单电芯均匀温场"],
                "limitations": ["未覆盖脉冲高频波形"],
                "is_public_dataset": False,
                "claims": [
                    {
                        "chunk_id": cid,
                        "section_role": "RESULTS",
                        "claim_type": "CAUSAL_MECHANISM",
                        "subject": "fast_charging_rate",
                        "predicate": "triggers",
                        "obj": "lithium_plating",
                        "statement": "高倍率快充在低温环境下会诱发负极析锂从而加速容量衰减。",
                        "effect_direction": "+",
                        "verbatim_quote": "high C-rate triggers lithium plating",
                        "evidence_loc": "Results",
                        "quantitative_value": 3.0,
                        "quantitative_unit": "C",
                        "quantitative_summary": "3C 以上析锂风险陡增",
                        "regime_conditions": {"temp": "<10C"},
                        "extracted_entities": ["fast_charging_rate", "lithium_plating", "capacity_fade"],
                        "confidence": 0.88,
                    }
                ],
                "gap_notes": [],
            },
            ensure_ascii=False,
        )

    p_mock = MockLLMProvider(default_handler=p_handler, model_name="mock-pllm")
    q_mock = MockLLMProvider(default_handler=q_handler, model_name="mock-qllm")
    return LLMGateway(privileged=PrivilegedLLM(p_mock), quarantined=QuarantinedLLM(q_mock, temperature=0.0)), p_mock, q_mock


def _create_mixed_user_folder(root: Path) -> Path:
    folder = root / "my_research_bundle"
    (folder / "papers").mkdir(parents=True)
    (folder / "data").mkdir(parents=True)
    (folder / ".hidden_dir").mkdir(parents=True)

    # Literature files (.md, .txt, .html)
    (folder / "papers" / "plating_mechanism.md").write_text(
        "# Abstract\n\nHigh C-rate triggers lithium plating under low ambient temperature.\n\n"
        "# Results\n\nAt 3C and 5C, irreversible lithium plating accelerates capacity fade.\n\n"
        "# Limitations\n\nPulse charging waveforms were not tested.\n",
        encoding="utf-8",
    )
    (folder / "papers" / "thermal_note.txt").write_text(
        "Fast charging increases internal Joule heating and accelerates SEI film growth.\n",
        encoding="utf-8",
    )
    (folder / "papers" / "report_snapshot.html").write_text(
        "<html><body><h1>1. Overview</h1><p>Battery pack thermal management mitigates fast-charge aging.</p></body></html>",
        encoding="utf-8",
    )

    # Dataset files (.csv, .tsv, .jsonl, .json)
    (folder / "data" / "lab_cycles.csv").write_text(
        "c_rate,peak_temp_c,capacity_fade_pct\n"
        "1.0,28.5,2.1\n"
        "2.0,36.0,5.4\n"
        "3.0,45.2,11.8\n"
        "4.0,56.1,21.5\n",
        encoding="utf-8",
    )
    (folder / "data" / "ambient_sweep.tsv").write_text(
        "ambient_c\tc_rate\tfade_pct\n"
        "0\t2.0\t16.4\n"
        "25\t2.0\t5.2\n",
        encoding="utf-8",
    )
    (folder / "data" / "cell_logs.jsonl").write_text(
        '{"cell_id": "A1", "c_rate": 3.0, "soh": 0.88}\n'
        '{"cell_id": "A2", "c_rate": 1.0, "soh": 0.97}\n',
        encoding="utf-8",
    )
    (folder / "data" / "summary_records.json").write_text(
        json.dumps(
            [
                {"chemistry": "NMC811", "max_safe_c": 2.5},
                {"chemistry": "LFP", "max_safe_c": 3.5},
            ]
        ),
        encoding="utf-8",
    )

    # Ignored hidden file and unsupported binary file
    (folder / ".hidden_dir" / "ignore_me.md").write_text("# Secret\nShould be ignored.", encoding="utf-8")
    (folder / "raw_image.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
    return folder


def test_scan_local_paths_and_dataset_profiler(tmp_path: Path) -> None:
    folder = _create_mixed_user_folder(tmp_path)
    manifest = scan_local_paths([folder])
    assert len(manifest.documents) == 3
    assert len(manifest.datasets) == 4
    assert len(manifest.unsupported) == 1
    assert "raw_image.png" in str(manifest.unsupported[0][0])

    md, rows, cols = build_dataset_profile_markdown(folder / "data" / "lab_cycles.csv")
    assert rows == 4
    assert cols == ["c_rate", "peak_temp_c", "capacity_fade_pct"]
    assert "Schema and Summary Statistics" in md
    assert "56.1" in md


@pytest.mark.asyncio
async def test_direct_local_directory_ingestion_lossless_and_idempotent(tmp_path: Path) -> None:
    folder = _create_mixed_user_folder(tmp_path)
    kb = KnowledgeBase("proj_local_dir", tmp_path / "proj_local_dir")
    ctx = CallerContext(role=ModuleRole.M0)
    # Even if Q-LLM marks low relevance, user-curated local files must NEVER be dropped!
    gw, _, q_mock = _build_local_ingest_gateway(force_low_relevance=True)

    report = await kb.ingest_local_directory(
        ctx=ctx,
        paths=[folder],
        llm=gw,
        topic="快充策略如何影响电动车电池寿命",
        current_year=2026,
    )

    # Every single document and dataset is unconditionally ingested
    assert report.scanned_documents == 3
    assert report.scanned_datasets == 4
    assert report.ingested_documents == 3
    assert report.ingested_datasets == 4
    assert not report.failed_files
    assert len(report.unsupported_files) == 1
    assert report.total_chunks_stored >= 7
    assert report.total_claims_extracted >= 7

    # All 4 datasets are immutably mounted in ReadOnlyDataVault with verified SHA-256
    vault_entries = kb.vault.list_entries(ctx)
    assert len(vault_entries) == 4
    for ve in vault_entries:
        verified_path = kb.vault.get_verified_path(ctx, ve.dataset_id)
        assert verified_path.exists()
    csv_entry = next(e for e in vault_entries if e.original_filename == "lab_cycles.csv")
    assert csv_entry.row_count == 4
    assert csv_entry.columns == ["c_rate", "peak_temp_c", "capacity_fade_pct"]

    # All 4 datasets are registered in L4 public datasets & linked to vault
    pub_ds = kb.info.list_public_datasets(ctx)
    assert len(pub_ds) == 4
    assert all(d.access_mode == "local_vault" for d in pub_ds)

    # All 7 sources (3 docs + 4 datasets) are searchable via L4 hybrid retrieval & Topic Tree
    all_sources = kb.info.list_sources(ctx)
    assert len(all_sources) == 7
    assert all(s.domain_match >= 0.85 for s in all_sources)
    assert all(call["tools"] is None for call in q_mock.call_history)

    landscape = kb.info.get_landscape(ctx)
    assert landscape.root is not None
    assert landscape.source_count == 7

    ds_hits = await kb.info.retrieve_chunks(ctx, query="lab_cycles peak_temp_c capacity_fade_pct", top_k=3)
    assert ds_hits
    assert any("peak_temp_c" in h.chunk.text for h in ds_hits)

    # Running ingestion a second time on the exact same folder is cleanly idempotent
    report_again = await kb.ingest_local_directory(
        ctx=ctx,
        paths=[folder],
        llm=gw,
        topic="快充策略如何影响电动车电池寿命",
        current_year=2026,
    )
    assert report_again.ingested_documents == 0
    assert report_again.ingested_datasets == 0
    assert len(report_again.skipped_existing) == 7
    assert len(kb.info.list_sources(ctx)) == 7
    assert len(kb.vault.list_entries(ctx)) == 4
    assert kb.ledger.verify_chain_integrity().ok is True


@pytest.mark.asyncio
async def test_local_only_deep_research_skips_web_search(tmp_path: Path) -> None:
    folder = _create_mixed_user_folder(tmp_path)
    kb = KnowledgeBase("proj_local_only", tmp_path / "proj_local_only")
    ctx = CallerContext(role=ModuleRole.M0)
    gw, _, _ = _build_local_ingest_gateway(force_low_relevance=False)

    # Router has an empty mock corpus — local_only must never call online search
    router = MultiSourceRouter([MockCorpusConnector([])])
    report = await kb.info.run_deep_research(
        ctx=ctx,
        topic="快充策略与电池寿命",
        llm=gw,
        router=router,
        verifier=CitationVerifier(online=False),
        local_paths=[folder],
        local_only=True,
        current_year=2026,
    )
    assert report.stop_reason == "local_only_ingested"
    assert report.total_sources == 7
    assert len(kb.vault.list_entries(ctx)) == 4
    assert report.landscape is not None
    assert report.landscape.root is not None
