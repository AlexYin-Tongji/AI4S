"""L4.3 Deep Research Engine: Multi-Round Plan -> Acquire/Quarantine Read -> Reflect -> Checkpoint Loop."""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from uuid import uuid4

from rsi.anchor.camel_guard import CaMeLGuard
from rsi.anchor.citation_verifier import CitationVerifier
from rsi.anchor.data_vault import ReadOnlyDataVault
from rsi.kb.info.chunker import DocumentFetcher, StructureAwareChunker
from rsi.kb.info.connectors import MultiSourceRouter, _hit_dedup_key
from rsi.kb.info.distiller import QuarantinedDistiller
from rsi.kb.info.local_ingestor import LocalDirectoryIngestor, scan_local_paths
from rsi.kb.info.models import (
    AtomicClaim,
    DeepReadCandidate,
    DeepResearchBudget,
    DeepResearchReport,
    DeepResearchRoundSummary,
    DocumentChunk,
    GapReadingNote,
    InfoSource,
    InitialFacetDecomposition,
    KnowledgeGap,
    PublicDatasetRecord,
    RawSearchHit,
    ReflectionUpdate,
    ResearchStepPlan,
    ResearchWorkingMemory,
    SearchFilter,
)
from rsi.kb.info.store import InformationStore
from rsi.kb.info.topic_tree import TopicTreeBuilder
from rsi.llm.gateway import LLMGateway
from rsi.types import (
    ActionKind,
    CallerContext,
    ReadingDepth,
    ResourceKind,
    SectionRole,
    SourceTier,
    VerificationStatus,
)

logger = logging.getLogger(__name__)

_DECOMPOSE_SYSTEM = """你是跨学科深度科研检索的初始规划师（Round 0 · STORM 多视角拆解）。
请将用户的研究课题拆解为 3-5 个互补的研究子面（facets），确保跨视角覆盖：
- 核心机理/理论模型视角
- 实证结果/量化基准视角
- 反例、失败边界与学术争议视角
- 测量方法、实验设计或公开数据集视角
并为每个子面提出 1-2 个高优先级初始知识缺口（initial_gaps）与关键专业检索术语（seed_terms，含中英文）。"""

_PLANNER_SYSTEM = """你是跨学科自主深度研究引擎的轮次规划器（Deep Research Planner，对标 Gemini Deep Research）。
请认真阅读当前完整的 ResearchWorkingMemory（包含每个子面已经读到的实质性结论、未解决的知识缺口、已经暴露的跨文献矛盾、新学到的术语、以及待精读队列），自主决定本轮检索与深读动作：
1. queries（最多 4 条）：每条查询必须绑定一个具体 target_gap_id，切勿重复已执行查询；利用上一轮刚学到的新术语或发现的矛盾条件去深挖！
2. snowballs（最多 3 条）：针对高价值已入库文献（填写 seed_source_id），选择 backward（追奠基文献）或 forward（追最新改进与反驳）；
3. deep_reads（最多 3 条）：针对已粗读（ABSTRACT_ONLY）或有关键未读章节的文献，指定 source_id 与 target_sections（如 METHODOLOGY, RESULTS, LIMITATIONS）做定向深读；
4. should_stop：仅当所有高优先级缺口已充分收敛、且至少收集到正反两面证据与边界条件时设为 true。"""

_REFLECTOR_SYSTEM = """你是跨学科深度研究的证据反思器（Evidence Reflector）。
你会阅读：
1. 当前的 ResearchWorkingMemory；
2. 本轮刚经过 CaMeL Q-LLM 清洗与核验的新文献实质结论、原子论断、假设/局限、以及定向 Gap 精读笔记。
请真正消化这些新资料并输出结构化 ReflectionUpdate：
- updated_facets：更新各子面的 coverage_score（0~1）、将新读到的实质结论压缩进 synthesized_findings（附 [source_id]），保留尚未解答的 open_subquestions；
- resolved_gap_ids：列出本轮已有充分证据解答的 gap_id；
- gap_note_updates：对仍在推进中的 gap_id 补充进展笔记；
- new_gaps：根据刚刚读到的论文内容、局限性或新现象，衍生出下一轮应该深挖的更深层 KnowledgeGap（这是 Deep Research 越搜越深的关键！）；
- new_contradictions：若新文献与已有结论存在冲突，显式登记 ContradictionNote 及疑似边界调节因素；
- new_discovered_terms：提取刚学到的关键专业术语/别名，便于下一轮精准检索；
- new_deep_read_candidates：若某篇仅读了摘要的文献显得非常关键，加入待精读队列。"""


def _classify_source_tier(hit: RawSearchHit, verify_status: VerificationStatus) -> SourceTier:
    venue_low = (hit.venue or "").lower()
    if hit.provider == "local_corpus":
        return SourceTier.PEER_REVIEWED
    if verify_status == VerificationStatus.GREY_VERIFIED:
        return SourceTier.GREY_LITERATURE
    if hit.provider == "arxiv" or venue_low == "arxiv":
        return SourceTier.PREPRINT
    if hit.doi or hit.pmcid or any(
        tok in venue_low
        for tok in (
            "nature", "science", "cell", "lancet", "pnas", "physical review", "journal",
            "transactions", "proceedings", "conference", "neurips", "icml", "iclr", "acl",
            "emnlp", "cvpr", "osdi", "sosp", "ieee", "acm", "econometrica", "aer", "review",
        )
    ):
        return SourceTier.PEER_REVIEWED
    if hit.provider in ("openalex", "semantic_scholar", "europe_pmc"):
        return SourceTier.PEER_REVIEWED if hit.venue else SourceTier.PREPRINT
    return SourceTier.GREY_LITERATURE


def _format_working_memory_for_llm(memory: ResearchWorkingMemory) -> str:
    lines: List[str] = [
        f"## ResearchWorkingMemory (session={memory.session_id}, round={memory.round_num})",
        f"- 课题：{memory.research_topic}",
        f"- 已入库文献数：{len(memory.ingested_source_ids)} | 已执行查询数：{len(memory.queries_executed)}",
    ]
    if memory.discovered_terms:
        lines.append(f"- 已发现关键术语：{', '.join(memory.discovered_terms[:25])}")

    lines.append("\n### 研究子面进展（Facets）")
    for f in memory.facets:
        lines.append(f"- [{f.facet_id}] **{f.title}**（视角：{f.perspective} | 覆盖度={f.coverage_score:.2f}）")
        if f.synthesized_findings:
            for item in f.synthesized_findings[-5:]:
                lines.append(f"  - 已得结论：{item}")
        if f.open_subquestions:
            lines.append(f"  - 未解子问题：{'; '.join(f.open_subquestions[:4])}")

    lines.append("\n### 当前知识缺口（Knowledge Gaps）")
    for g in memory.gaps:
        notes = f" | 已有笔记：{'; '.join(g.evidence_notes[-2:])}" if g.evidence_notes else ""
        lines.append(
            f"- [{g.gap_id}] status={g.status} | kind={g.kind} | priority={g.priority:.2f} | facet={g.facet_id} : {g.description}{notes}"
        )

    if memory.contradictions:
        lines.append("\n### 已暴露跨文献矛盾（Contradictions）")
        for c in memory.contradictions[-8:]:
            lines.append(
                f"- [{c.contradiction_id}] {c.topic}：{c.side_a_summary} VS {c.side_b_summary}（疑似边界：{c.suspected_boundary_factor or '待查'}）"
            )

    if memory.deep_read_queue:
        lines.append("\n### 待精读全文队列（Deep Read Queue）")
        for d in memory.deep_read_queue[:8]:
            secs = ",".join(s.value for s in d.target_sections) or "RESULTS,LIMITATIONS"
            lines.append(f"- [{d.source_id}] {d.title}（原因：{d.reason} | 建议章节：{secs}）")

    if memory.queries_executed:
        lines.append("\n### 已执行过的查询（禁止重复）")
        for q in memory.queries_executed[-20:]:
            lines.append(f"- {q}")

    return "\n".join(lines)


def _format_round_evidence_for_reflector(
    new_sources: Sequence[InfoSource],
    gap_notes: Sequence[GapReadingNote],
) -> str:
    if not new_sources and not gap_notes:
        return "（本轮未获得新的有效入库文献或精读笔记）"
    lines: List[str] = []
    for s in new_sources:
        lines.append(
            f"### [{s.source_id}] ({s.pub_year}, {s.study_design.value}, {s.reading_depth.value}, ESS={s.ess_single:.2f}) {s.title}"
        )
        if s.problem_summary:
            lines.append(f"- 研究问题：{s.problem_summary[:300]}")
        if s.method_summary:
            lines.append(f"- 方法设计：{s.method_summary[:300]}")
        if s.key_results_summary:
            lines.append(f"- 核心结果：{s.key_results_summary[:400]}")
        elif s.abstract_summary:
            lines.append(f"- 摘要要点：{s.abstract_summary[:350]}")
        if s.assumptions:
            lines.append(f"- 前提假设：{'; '.join(s.assumptions[:4])}")
        if s.limitations:
            lines.append(f"- 局限与失败边界：{'; '.join(s.limitations[:4])}")
        if s.claims:
            lines.append("- 关键原子论断：")
            for c in s.claims[:6]:
                q_str = f" [量化: {c.quantitative_summary or c.quantitative_value}]" if (c.quantitative_summary or c.quantitative_value is not None) else ""
                reg_str = f" [边界: {c.regime_conditions}]" if c.regime_conditions else ""
                lines.append(
                    f"  - [{c.claim_id} @ {c.section_role.value}] ({c.claim_type.value}, dir={c.effect_direction.value}) "
                    f"{c.statement or f'{c.subject} {c.predicate} {c.obj}'}{q_str}{reg_str}"
                )
    if gap_notes:
        lines.append("\n### 定向 Gap 精读笔记")
        for gn in gap_notes[:16]:
            lines.append(
                f"- gap={gn.gap_id} | source={gn.source_id} | stance={gn.supports_or_contradicts} : {gn.answer_summary}"
            )
    return "\n".join(lines)


class DeepResearchEngine:
    """Multi-round content-driven deep research state machine for L4 Information Layer."""

    def __init__(
        self,
        llm: LLMGateway,
        router: MultiSourceRouter,
        verifier: CitationVerifier,
        store: InformationStore,
        fetcher: Optional[DocumentFetcher] = None,
        chunker: Optional[StructureAwareChunker] = None,
        distiller: Optional[QuarantinedDistiller] = None,
        topic_tree_builder: Optional[TopicTreeBuilder] = None,
        vault: Optional[ReadOnlyDataVault] = None,
    ) -> None:
        self.llm = llm
        self.router = router
        self.verifier = verifier
        self.store = store
        self.fetcher = fetcher or DocumentFetcher(online=verifier.online)
        self.chunker = chunker or StructureAwareChunker()
        self.distiller = distiller or QuarantinedDistiller(llm=llm)
        self.topic_tree_builder = topic_tree_builder
        self.vault = vault

    async def _decompose_facets(
        self,
        topic: str,
        local_titles: Sequence[str] = (),
    ) -> ResearchWorkingMemory:
        local_hint = (
            "\n用户额外挂载了以下本地资料：" + "、".join(local_titles[:10])
            if local_titles
            else ""
        )
        decomp = await self.llm.privileged.complete_structured(
            system_prompt=_DECOMPOSE_SYSTEM,
            user_prompt=f"研究课题：{topic}{local_hint}\n请拆解跨学科多视角研究子面与初始知识缺口。",
            schema_cls=InitialFacetDecomposition,
            call_tag="l4_decompose_facets",
        )
        return ResearchWorkingMemory(
            research_topic=topic,
            round_num=0,
            facets=decomp.facets,
            gaps=decomp.initial_gaps,
            discovered_terms=decomp.seed_terms,
        )

    async def _plan_round(
        self,
        memory: ResearchWorkingMemory,
        round_num: int,
        budget: DeepResearchBudget,
        available_sources: Sequence[InfoSource],
    ) -> ResearchStepPlan:
        source_catalog = "\n".join(
            f"- [{s.source_id}] ({s.pub_year}, {s.reading_depth.value}, refs={len(s.references_ids)}, claims={len(s.claims)}) {s.title}"
            for s in available_sources[-15:]
        ) or "（暂无已入库文献）"
        wm_text = _format_working_memory_for_llm(memory)
        plan = await self.llm.privileged.complete_structured(
            system_prompt=_PLANNER_SYSTEM,
            user_prompt=(
                f"{wm_text}\n\n"
                f"### 当前轮次约束\n"
                f"- 即将执行第 {round_num}/{budget.max_rounds} 轮（最低要求 {budget.min_rounds} 轮）\n"
                f"- 已入库文献上限：{len(memory.ingested_source_ids)}/{budget.max_sources_total}\n\n"
                f"### 可供引文滚雪球或定向深读的已入库文献目录\n{source_catalog}\n\n"
                "请仔细对照上述工作记忆中的已得结论、矛盾与未解缺口，输出本轮 ResearchStepPlan。"
            ),
            schema_cls=ResearchStepPlan,
            call_tag=f"l4_plan_r{round_num}",
        )
        if round_num < budget.min_rounds and plan.should_stop:
            plan = plan.model_copy(update={"should_stop": False, "stop_rationale": ""})
        return plan

    async def _ingest_single_hit(
        self,
        ctx: CallerContext,
        hit: RawSearchHit,
        memory: ResearchWorkingMemory,
        current_year: int,
        enable_triage: bool,
        allow_full_text: bool,
    ) -> Tuple[Optional[InfoSource], List[DocumentChunk], List[GapReadingNote]]:
        is_local = hit.provider == "local_corpus" and bool(hit.local_path)
        if is_local:
            verify_status = VerificationStatus.FORMAT_VALID_UNCHECKED
            verify_reason = "User-mounted local document"
            matched_year = hit.pub_year or current_year
            canonical_doi = hit.doi
            canonical_arxiv = hit.arxiv_id
        else:
            verify = await self.verifier.verify(
                title=hit.title,
                pub_year=hit.pub_year,
                doi=hit.doi,
                arxiv_id=hit.arxiv_id,
                url=hit.url,
                current_year=current_year,
                authors=hit.authors,
                retrieved_from=hit.provider,
            )
            admitted = verify.status in (VerificationStatus.VERIFIED, VerificationStatus.GREY_VERIFIED)
            if self.verifier.online and not admitted:
                raise ValueError(f"Citation verification rejected '{hit.title}': {verify.reason}")
            verify_status = verify.status
            verify_reason = verify.reason
            matched_year = verify.matched_year or hit.pub_year or current_year
            canonical_doi = verify.canonical_doi or hit.doi
            canonical_arxiv = verify.canonical_arxiv_id or hit.arxiv_id

        # Stage-A Triage (skip for user-mounted local docs)
        target_sections: Optional[List[SectionRole]] = None
        should_fetch_full = allow_full_text
        if enable_triage and not is_local:
            triage_env = await self.distiller.triage_hit(hit, memory.research_topic, memory.facets)
            verdict = triage_env.data
            if not verdict.is_relevant or verdict.domain_match < 0.30:
                return None, [], []
            should_fetch_full = allow_full_text and verdict.recommend_full_text
            if verdict.target_sections:
                target_sections = list(verdict.target_sections)

        # Fetch full-text (or fallback abstract) and run structure-aware chunking
        source_id = f"src_{uuid4().hex[:10]}"
        fetched = await self.fetcher.fetch(hit, fetch_full_text=should_fetch_full)
        chunks = self.chunker.chunk(source_id=source_id, markdown_text=fetched.raw_markdown)

        # Stage-B Section-guided Q-LLM quarantine distillation
        distill_env, gap_notes = await self.distiller.distill_chunks(
            hit=hit,
            chunks=chunks,
            topic=memory.research_topic,
            active_gaps=memory.gaps,
            reading_depth=fetched.reading_depth,
            priority_sections=target_sections,
        )
        bundle = distill_env.data
        if not bundle.is_topic_relevant or bundle.domain_match < 0.30:
            return None, [], []

        source_tier = _classify_source_tier(hit, verify_status)
        effective_depth = (
            ReadingDepth.SECTION_SELECTIVE
            if (fetched.reading_depth == ReadingDepth.FULL_TEXT_CHUNKED and target_sections and len(chunks) > 10)
            else fetched.reading_depth
        )
        tags: List[str] = [
            f"round_{hit.search_round}",
            f"provider:{hit.provider}",
            f"depth:{effective_depth.value}",
            f"tier:{source_tier.value}",
            f"design:{bundle.study_design.value}",
        ]
        if verify_status == VerificationStatus.GREY_VERIFIED:
            tags.append("GREY_LITERATURE")
        if is_local:
            tags.append("LOCAL_DOCUMENT")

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
            title=hit.title or bundle.title,
            authors=hit.authors,
            pub_year=matched_year or bundle.pub_year,
            venue=hit.venue or bundle.venue,
            doi=canonical_doi,
            arxiv_id=canonical_arxiv,
            pmcid=hit.pmcid,
            url=hit.url,
            sample_size=max(0, bundle.sample_size),
            source_tier=source_tier,
            study_design=bundle.study_design,
            reading_depth=effective_depth,
            domain_match=bundle.domain_match,
            verification_status=verify_status,
            verification_reason=verify_reason,
            abstract_summary=bundle.abstract_summary,
            problem_summary=bundle.problem_summary,
            method_summary=bundle.method_summary,
            key_results_summary=bundle.key_results_summary,
            assumptions=bundle.assumptions,
            limitations=bundle.limitations,
            citation_count=hit.citation_count,
            references_ids=hit.references_ids[:12],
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

        # Register discovered public dataset if grounded in text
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

    async def _run_targeted_deep_read(
        self,
        ctx: CallerContext,
        source_id: str,
        target_sections: Sequence[SectionRole],
        memory: ResearchWorkingMemory,
        current_year: int,
    ) -> Tuple[Optional[InfoSource], List[GapReadingNote]]:
        """Re-read specific sections (or upgrade ABSTRACT_ONLY -> full text) of an already-ingested source."""
        src = self.store.get_source(ctx, source_id)
        if src is None:
            return None, []
        existing_chunks = self.store.list_chunks(ctx, source_id=source_id)
        raw_md = self.store.read_raw_document(ctx, source_id) or ""

        # If previously ABSTRACT_ONLY, try fetching full text now
        orig_bytes: Optional[bytes] = None
        orig_ext = ""
        orig_mime = ""
        ft_origin = src.fulltext_origin
        if src.reading_depth == ReadingDepth.ABSTRACT_ONLY:
            hit = RawSearchHit(
                provider="deep_read_upgrade",
                title=src.title,
                authors=src.authors,
                pub_year=src.pub_year,
                venue=src.venue,
                doi=src.doi,
                arxiv_id=src.arxiv_id,
                pmcid=src.pmcid,
                url=src.url,
                raw_text=src.abstract_summary or raw_md,
                search_round=memory.round_num + 1,
            )
            fetched = await self.fetcher.fetch(hit, fetch_full_text=True)
            if fetched.reading_depth != ReadingDepth.ABSTRACT_ONLY:
                raw_md = fetched.raw_markdown
                orig_bytes = fetched.original_bytes
                orig_ext = fetched.original_ext
                orig_mime = fetched.original_mime
                ft_origin = fetched.origin
                existing_chunks = self.chunker.chunk(source_id=src.source_id, markdown_text=raw_md)
                src = src.model_copy(update={"reading_depth": ReadingDepth.FULL_TEXT_CHUNKED})
        else:
            hit = RawSearchHit(
                provider="deep_read_sections",
                title=src.title,
                authors=src.authors,
                pub_year=src.pub_year,
                venue=src.venue,
                doi=src.doi,
                arxiv_id=src.arxiv_id,
                pmcid=src.pmcid,
                url=src.url,
                raw_text=src.abstract_summary,
                search_round=memory.round_num + 1,
            )

        if not existing_chunks:
            return None, []

        distill_env, gap_notes = await self.distiller.distill_chunks(
            hit=hit,
            chunks=existing_chunks,
            topic=memory.research_topic,
            active_gaps=memory.gaps,
            reading_depth=src.reading_depth,
            priority_sections=list(target_sections) if target_sections else [SectionRole.RESULTS, SectionRole.LIMITATIONS],
        )
        bundle = distill_env.data
        existing_keys = {(c.subject.lower(), c.predicate.lower(), c.obj.lower()) for c in src.claims}
        merged_claims = list(src.claims)
        for c in bundle.claims:
            k = (c.subject.strip().lower(), c.predicate.strip().lower(), c.obj.strip().lower())
            if k not in existing_keys:
                existing_keys.add(k)
                merged_claims.append(
                    AtomicClaim(
                        source_id=src.source_id,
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
                )
        updated_src = src.model_copy(
            update={
                "method_summary": bundle.method_summary or src.method_summary,
                "key_results_summary": bundle.key_results_summary or src.key_results_summary,
                "assumptions": list(dict.fromkeys([*src.assumptions, *bundle.assumptions]))[:12],
                "limitations": list(dict.fromkeys([*src.limitations, *bundle.limitations]))[:12],
                "claims": merged_claims,
                "quarantine_verified": src.quarantine_verified and distill_env.quarantine_verified,
            }
        )
        persisted = self.store.ingest_source_bundle(
            ctx=ctx,
            source=updated_src,
            chunks=existing_chunks,
            raw_markdown=raw_md or None,
            current_year=current_year,
            original_bytes=orig_bytes,
            original_ext=orig_ext,
            original_mime=orig_mime,
            fulltext_origin=ft_origin,
        )
        return persisted, [gn.model_copy(update={"source_id": persisted.source_id}) for gn in gap_notes]

    async def _reflect_and_update_memory(
        self,
        memory: ResearchWorkingMemory,
        round_num: int,
        new_sources: Sequence[InfoSource],
        gap_notes: Sequence[GapReadingNote],
        deep_read_sources: Sequence[str],
    ) -> Tuple[ResearchWorkingMemory, str]:
        wm_text = _format_working_memory_for_llm(memory)
        ev_text = _format_round_evidence_for_reflector(new_sources, gap_notes)
        reflection = await self.llm.privileged.complete_structured(
            system_prompt=_REFLECTOR_SYSTEM,
            user_prompt=(
                f"{wm_text}\n\n"
                f"## 第 {round_num} 轮新获得的已清洗证据与精读笔记\n{ev_text}\n\n"
                "请综合吸收本轮证据，更新子面进展、关闭已解答缺口、登记暴露的矛盾，并提出下一轮应深挖的新缺口。"
            ),
            schema_cls=ReflectionUpdate,
            call_tag=f"l4_reflect_r{round_num}",
        )

        # Merge facets (preserve existing facets not explicitly returned)
        facet_map = {f.facet_id: f for f in memory.facets}
        for uf in reflection.updated_facets:
            facet_map[uf.facet_id] = uf
        merged_facets = list(facet_map.values())

        # Update existing gaps & append newly spawned gaps
        resolved_set = set(reflection.resolved_gap_ids)
        updated_gaps: List[KnowledgeGap] = []
        existing_gap_ids: set[str] = set()
        for g in memory.gaps:
            existing_gap_ids.add(g.gap_id)
            notes = list(g.evidence_notes)
            if g.gap_id in reflection.gap_note_updates and reflection.gap_note_updates[g.gap_id]:
                notes.append(reflection.gap_note_updates[g.gap_id])
            for gn in gap_notes:
                if gn.gap_id == g.gap_id:
                    notes.append(f"[{gn.source_id} · {gn.supports_or_contradicts}] {gn.answer_summary[:180]}")
            new_status = "resolved" if g.gap_id in resolved_set else g.status
            updated_gaps.append(g.model_copy(update={"status": new_status, "evidence_notes": notes[-6:]}))

        for ng in reflection.new_gaps:
            if ng.gap_id not in existing_gap_ids:
                existing_gap_ids.add(ng.gap_id)
                updated_gaps.append(ng)

        # Merge contradictions & discovered terms
        seen_ctr = {c.topic.strip().lower() for c in memory.contradictions}
        merged_ctrs = list(memory.contradictions)
        for nc in reflection.new_contradictions:
            if nc.topic.strip().lower() not in seen_ctr:
                seen_ctr.add(nc.topic.strip().lower())
                merged_ctrs.append(nc)

        merged_terms = list(dict.fromkeys([*memory.discovered_terms, *reflection.new_discovered_terms]))[:40]

        # Update deep-read queue (remove sources already deep-read this round)
        done_dr = set(deep_read_sources)
        dr_map: Dict[str, DeepReadCandidate] = {
            d.source_id: d for d in memory.deep_read_queue if d.source_id not in done_dr
        }
        for cand in reflection.new_deep_read_candidates:
            if cand.source_id not in done_dr:
                dr_map[cand.source_id] = cand

        new_claims_count = sum(len(s.claims) for s in new_sources)
        ingested_ids = list(dict.fromkeys([*memory.ingested_source_ids, *(s.source_id for s in new_sources)]))
        next_memory = memory.model_copy(
            update={
                "round_num": round_num,
                "facets": merged_facets,
                "gaps": updated_gaps,
                "contradictions": merged_ctrs,
                "discovered_terms": merged_terms,
                "deep_read_queue": list(dr_map.values())[:12],
                "ingested_source_ids": ingested_ids,
                "marginal_gain_history": [*memory.marginal_gain_history, float(new_claims_count)],
            }
        )
        return next_memory, reflection.reflection_summary

    async def _run_loop(
        self,
        ctx: CallerContext,
        memory: ResearchWorkingMemory,
        budget: DeepResearchBudget,
        start_round: int,
        local_paths: Optional[Sequence[Path]] = None,
        current_year: Optional[int] = None,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> DeepResearchReport:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.EXTERNAL_SEARCH, ActionKind.EXECUTE_SEARCH)
        now_year = current_year or datetime.now(timezone.utc).year
        existing_sources = self.store.list_sources(ctx, include_banned=True)
        seen_keys: set[str] = set()
        for s in existing_sources:
            seen_keys.add(f"title:{re.sub(r'[^a-z0-9\u4e00-\u9fff]+', '', s.title.lower())}")
            if s.doi:
                seen_keys.add(f"doi:{s.doi.strip().lower()}")
            if s.arxiv_id:
                seen_keys.add(f"arxiv:{re.sub(r'v\\d+$', '', s.arxiv_id.strip().lower())}")
            if s.pmcid:
                seen_keys.add(f"pmcid:{s.pmcid.strip().upper()}")

        round_summaries: List[DeepResearchRoundSummary] = []
        stop_reason = "max_rounds_reached"
        low_gain_streak = 0
        max_round_index = start_round + budget.max_rounds - 1

        for r_idx in range(start_round, max_round_index + 1):
            if len(memory.ingested_source_ids) >= budget.max_sources_total:
                stop_reason = "max_sources_total_reached"
                break

            active_sources = self.store.list_sources(ctx, include_banned=False)
            if on_progress:
                on_progress(f"L4 深研究第 {r_idx} 轮 · 读取工作记忆并规划动作")
            plan = await self._plan_round(memory, r_idx, budget, active_sources)

            if plan.should_stop and active_sources and r_idx >= start_round + budget.min_rounds - 1:
                stop_reason = plan.stop_rationale or "planner_converged"
                break

            candidate_hits: List[RawSearchHit] = []
            queries_run: List[str] = []
            snowball_seeds: List[str] = []

            # 1. Execute planned search queries
            tried_set = {q.strip().lower() for q in memory.queries_executed}
            for pq in plan.queries:
                q_clean = pq.query.strip()
                if not q_clean or q_clean.lower() in tried_set:
                    continue
                tried_set.add(q_clean.lower())
                queries_run.append(q_clean)
                memory.queries_executed.append(q_clean)
                if on_progress:
                    on_progress(f"L4 深研究第 {r_idx} 轮 · 检索：{q_clean[:42]}")
                try:
                    batch = await self.router.search(
                        q_clean,
                        limit_per_connector=budget.max_hits_per_query,
                        filters=SearchFilter(source_kinds=[pq.source_kind]),
                        round_num=r_idx,
                    )
                    candidate_hits.extend(batch)
                except Exception as exc:
                    logger.warning("L4 search query '%s' failed: %s", q_clean, exc)

            # 2. Execute planned citation snowballs
            source_map = {s.source_id: s for s in active_sources}
            for sb in plan.snowballs:
                seed = source_map.get(sb.seed_source_id)
                if seed is None:
                    continue
                snowball_seeds.append(seed.source_id)
                if on_progress:
                    on_progress(f"L4 深研究第 {r_idx} 轮 · 引文滚雪球({sb.direction})：{seed.title[:32]}")
                sb_hits = await self.router.snowball(
                    seed, direction=sb.direction, limit=budget.max_hits_per_query, round_num=r_idx
                )
                candidate_hits.extend(sb_hits)

            # Deduplicate candidate hits across providers and prior rounds
            deduped: List[RawSearchHit] = []
            remaining_capacity = max(0, budget.max_sources_total - len(memory.ingested_source_ids))
            for h in candidate_hits:
                dk = _hit_dedup_key(h)
                tkey = f"title:{re.sub(r'[^a-z0-9\u4e00-\u9fff]+', '', h.title.lower())}"
                if dk in seen_keys or tkey in seen_keys:
                    continue
                seen_keys.add(dk)
                seen_keys.add(tkey)
                deduped.append(h)
                if len(deduped) >= max(remaining_capacity, 1) * 2:
                    break

            # 3. Acquire, chunk & CaMeL-quarantine distill concurrently
            sem = asyncio.Semaphore(4)
            new_sources: List[InfoSource] = []
            round_gap_notes: List[GapReadingNote] = []
            new_chunks_count = 0
            rejected_hits = 0

            async def _worker(idx: int, hit: RawSearchHit):
                async with sem:
                    return await self._ingest_single_hit(
                        ctx=ctx,
                        hit=hit,
                        memory=memory,
                        current_year=now_year,
                        enable_triage=budget.enable_triage,
                        allow_full_text=(idx < budget.max_fulltext_per_round),
                    )

            results = await asyncio.gather(*(_worker(i, h) for i, h in enumerate(deduped)), return_exceptions=True)
            for res in results:
                if isinstance(res, Exception):
                    rejected_hits += 1
                    logger.warning("L4 hit skipped: %s", res)
                    continue
                src, chks, notes = res
                if src is not None:
                    new_sources.append(src)
                    new_chunks_count += len(chks)
                round_gap_notes.extend(notes)

            # 3b. Losslessly ingest ALL user-supplied local documents & datasets on the first round
            if r_idx == start_round and local_paths:
                local_ingestor = LocalDirectoryIngestor(
                    store=self.store,
                    llm=self.llm,
                    vault=self.vault,
                    fetcher=self.fetcher,
                    chunker=self.chunker,
                    distiller=self.distiller,
                    topic_tree_builder=None,
                )
                local_report = await local_ingestor.ingest(
                    ctx=ctx,
                    paths=local_paths,
                    topic=memory.research_topic,
                    active_gaps=memory.gaps,
                    current_year=now_year,
                    rebuild_topic_tree=False,
                    on_progress=on_progress,
                )
                for lsrc in local_report.ingested_sources:
                    new_sources.append(lsrc)
                    seen_keys.add(f"title:{re.sub(r'[^a-z0-9\u4e00-\u9fff]+', '', lsrc.title.lower())}")
                new_chunks_count += local_report.total_chunks_stored
                round_gap_notes.extend(local_report.gap_notes)
                rejected_hits += len(local_report.failed_files)

            # 4. Execute planned targeted deep-reads on existing sources
            deep_read_done: List[str] = []
            for dr in plan.deep_reads:
                if dr.source_id not in source_map:
                    continue
                if on_progress:
                    on_progress(f"L4 深研究第 {r_idx} 轮 · 定向精读：{dr.source_id}")
                upgraded, dr_notes = await self._run_targeted_deep_read(
                    ctx=ctx,
                    source_id=dr.source_id,
                    target_sections=dr.target_sections,
                    memory=memory,
                    current_year=now_year,
                )
                if upgraded is not None:
                    deep_read_done.append(dr.source_id)
                    if upgraded.source_id not in {s.source_id for s in new_sources}:
                        new_sources.append(upgraded)
                round_gap_notes.extend(dr_notes)

            # 5. Reflect on sanitized evidence and evolve WorkingMemory
            if on_progress:
                on_progress(f"L4 深研究第 {r_idx} 轮 · 反思新证据并更新知识缺口")
            memory, refl_summary = await self._reflect_and_update_memory(
                memory=memory,
                round_num=r_idx,
                new_sources=new_sources,
                gap_notes=round_gap_notes,
                deep_read_sources=deep_read_done,
            )

            new_claims_count = sum(len(s.claims) for s in new_sources)
            summary = DeepResearchRoundSummary(
                round_num=r_idx,
                strategy_summary=plan.round_strategy_summary,
                queries_run=queries_run,
                snowball_seeds=snowball_seeds,
                deep_read_sources=deep_read_done,
                new_sources_ingested=len(new_sources),
                new_chunks_stored=new_chunks_count,
                new_claims_extracted=new_claims_count,
                rejected_hits=rejected_hits,
                reflection_summary=refl_summary,
            )
            round_summaries.append(summary)
            self.store.save_round_checkpoint(
                ctx=ctx,
                session_id=memory.session_id,
                round_num=r_idx,
                plan=plan,
                memory=memory,
                summary=summary,
            )

            # Convergence checks
            open_gaps = [g for g in memory.gaps if g.status in ("open", "investigating")]
            if not open_gaps and r_idx >= start_round + budget.min_rounds - 1:
                stop_reason = "all_gaps_resolved"
                break
            if new_claims_count < budget.min_marginal_new_claims:
                low_gain_streak += 1
            else:
                low_gain_streak = 0
            if low_gain_streak >= 2 and r_idx >= start_round + budget.min_rounds - 1:
                stop_reason = "marginal_gain_converged"
                break

        memory = memory.model_copy(update={"stop_reason": stop_reason})
        self.store.save_session_memory(ctx, memory, status="completed")

        landscape = None
        if self.topic_tree_builder is not None:
            if on_progress:
                on_progress("L4 深研究收尾 · 构建 RAPTOR 分层主题摘要树")
            landscape = await self.topic_tree_builder.build_tree(ctx, memory.research_topic, memory=memory)

        all_sources = self.store.list_sources(ctx, include_banned=False)
        all_chunks = self.store.list_chunks(ctx, include_banned=False)
        all_claims = self.store.list_claims(ctx, include_banned=False)
        return DeepResearchReport(
            session_id=memory.session_id,
            research_topic=memory.research_topic,
            rounds_executed=len(round_summaries),
            total_sources=len(all_sources),
            total_chunks=len(all_chunks),
            total_claims=len(all_claims),
            stop_reason=stop_reason,
            working_memory=memory,
            round_summaries=round_summaries,
            landscape=landscape,
        )

    async def run(
        self,
        ctx: CallerContext,
        topic: str,
        budget: Optional[DeepResearchBudget] = None,
        local_paths: Optional[Sequence[Path]] = None,
        current_year: Optional[int] = None,
        on_progress: Optional[Callable[[str], None]] = None,
        local_only: bool = False,
    ) -> DeepResearchReport:
        """Start a fresh multi-round deep research session (or local-only direct ingestion)."""
        eff_budget = budget or DeepResearchBudget()
        now_year = current_year or datetime.now(timezone.utc).year
        local_titles: List[str] = []
        if local_paths:
            manifest = scan_local_paths(local_paths)
            local_titles = [
                *(f"[文献] {p.name}" for p in manifest.documents),
                *(f"[数据] {p.name}" for p in manifest.datasets),
            ]

        if local_only:
            if not local_paths:
                raise ValueError("local_only=True requires at least one path in local_paths")
            if on_progress:
                on_progress("L4 本地直通模式 · 直接将目录内全部文献与数据剖析入库")
            ingestor = LocalDirectoryIngestor(
                store=self.store,
                llm=self.llm,
                vault=self.vault,
                fetcher=self.fetcher,
                chunker=self.chunker,
                distiller=self.distiller,
                topic_tree_builder=self.topic_tree_builder,
            )
            local_report = await ingestor.ingest(
                ctx=ctx,
                paths=local_paths,
                topic=topic,
                current_year=now_year,
                rebuild_topic_tree=True,
                on_progress=on_progress,
            )
            all_sources = self.store.list_sources(ctx, include_banned=False)
            all_chunks = self.store.list_chunks(ctx, include_banned=False)
            all_claims = self.store.list_claims(ctx, include_banned=False)
            memory = ResearchWorkingMemory(
                research_topic=topic,
                round_num=1,
                ingested_source_ids=[s.source_id for s in all_sources],
                stop_reason="local_only_ingested",
            )
            self.store.save_session_memory(ctx, memory, status="completed")
            summary = DeepResearchRoundSummary(
                round_num=1,
                strategy_summary=(
                    f"本地目录直通入库：{local_report.ingested_documents} 篇文献、"
                    f"{local_report.ingested_datasets} 份数据"
                ),
                new_sources_ingested=len(local_report.ingested_sources),
                new_chunks_stored=local_report.total_chunks_stored,
                new_claims_extracted=local_report.total_claims_extracted,
                rejected_hits=len(local_report.failed_files),
                reflection_summary="用户提供的本地目录资料已全量无损入库并构建主题导览树。",
            )
            return DeepResearchReport(
                session_id=memory.session_id,
                research_topic=topic,
                rounds_executed=1,
                total_sources=len(all_sources),
                total_chunks=len(all_chunks),
                total_claims=len(all_claims),
                stop_reason="local_only_ingested",
                working_memory=memory,
                round_summaries=[summary],
                landscape=local_report.landscape,
            )

        if on_progress:
            on_progress("L4 深研究 Round 0 · 多视角拆解课题与初始知识缺口")
        memory = await self._decompose_facets(topic, local_titles=local_titles)
        self.store.save_session_memory(ctx, memory, status="running")
        return await self._run_loop(
            ctx=ctx,
            memory=memory,
            budget=eff_budget,
            start_round=1,
            local_paths=local_paths,
            current_year=now_year,
            on_progress=on_progress,
        )

    async def run_targeted_followup(
        self,
        ctx: CallerContext,
        session_id: str,
        new_gaps: Sequence[KnowledgeGap],
        max_rounds: int = 2,
        budget: Optional[DeepResearchBudget] = None,
        current_year: Optional[int] = None,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> DeepResearchReport:
        """Resume an existing L4 session with newly injected gaps (from L2/L3 spiral)."""
        memory = self.store.load_working_memory(ctx, session_id=session_id)
        if memory is None:
            raise KeyError(f"Unknown L4 deep research session: {session_id}")
        existing_ids = {g.gap_id for g in memory.gaps}
        merged_gaps = list(memory.gaps)
        for ng in new_gaps:
            if ng.gap_id not in existing_ids:
                merged_gaps.append(ng)
                existing_ids.add(ng.gap_id)
        memory = memory.model_copy(update={"gaps": merged_gaps, "stop_reason": ""})
        self.store.save_session_memory(ctx, memory, status="running")

        eff_budget = (budget or DeepResearchBudget()).model_copy(
            update={"min_rounds": 1, "max_rounds": max(1, max_rounds)}
        )
        return await self._run_loop(
            ctx=ctx,
            memory=memory,
            budget=eff_budget,
            start_round=memory.round_num + 1,
            current_year=current_year,
            on_progress=on_progress,
        )
