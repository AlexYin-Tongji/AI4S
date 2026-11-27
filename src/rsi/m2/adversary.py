"""Clean-Context Anonymous Adversarial Critic for M2 Candidate Hypotheses (V3.0 Lightweight Gate)."""

from __future__ import annotations

from typing import Dict, List, Optional
from pydantic import model_validator

from rsi.evolve.registry import EvolveBlockRegistry
from rsi.kb.models import HypothesisSet, ResearchProgramCharter
from rsi.llm.gateway import LLMGateway
from rsi.m1.schemas import InquiryObjective
from rsi.m2.prompts import M2_ADVERSARY_SYSTEM_PROMPT
from rsi.m2.review_scope import ReviewedDraft, issue_id
from rsi.m2.review_evidence import probe_evidence
from rsi.m2.schemas import (
    AdversarialCritiqueDraft,
    AdversarialCritiqueReport,
    CritiqueFinding,
    DedupReport,
    HypothesisDraftItem,
    HypothesisSetDraft,
)
from rsi.types import CallerContext

CORE_BLOCKER_CATEGORIES = frozenset({"STRAWMAN_H0", "UNFALSIFIABLE", "NON_DISTINGUISHABLE"})


def accepted_review(hset: HypothesisSet) -> bool:
    report = hset.critique_summary
    aliases = report.get("alias_map")
    return (
        report.get("verdict") in {"PASS", "MINOR_NOTES"}
        and report.get("summary") != "Adversary disabled"
        and isinstance(aliases, dict)
        and len(aliases) == len(hset.competing_hypotheses)
        and set(aliases.values()) == {h.hid for h in hset.competing_hypotheses}
    )


class AdversarialCritic:
    """Audits anonymized Candidate A/B/C hypotheses in an isolated clean LLM context.

    V3.0 enforces a strict scope boundary: only core scientific red flags
    (STRAWMAN_H0, UNFALSIFIABLE, NON_DISTINGUISHABLE) can block preregistration.
    Experimental grid density, spline coverage, and sample size belong to M3.
    """

    def __init__(self, llm: LLMGateway, evolve_registry: Optional[EvolveBlockRegistry]) -> None:
        self.llm = llm
        self.evolve_registry = evolve_registry

    async def critique(
        self,
        ctx: CallerContext,
        charter: ResearchProgramCharter,
        objective: InquiryObjective,
        candidates: List[HypothesisDraftItem],
        probe_dists: Dict[str, List[float]],
        dedup_report: DedupReport,
        previous: ReviewedDraft | None = None,
    ) -> AdversarialCritiqueReport:
        draft = HypothesisSetDraft(competing_hypotheses=candidates, probe=dedup_report.probe)
        previous = previous if previous and previous.supports_followup(draft) else None
        alias_map = (
            previous.report.alias_map.copy()
            if previous
            else {f"Candidate_{chr(65 + i)}": h.hid for i, h in enumerate(candidates)}
        )
        aliases = {hid: alias for alias, hid in alias_map.items()}
        blocks: List[str] = []
        for cand in candidates:
            alias = aliases[cand.hid]
            preds = "; ".join(
                f"{p.metric}: {p.severe_falsification_rule}" for p in cand.falsifiable_predictions
            )
            blocks.append(
                f"[{alias}] role={cand.role.value} | prior_weight={cand.prior_weight:.3f}\n"
                f"  summary: {cand.summary}\n"
                f"  falsifiable_predictions: {preds or 'NONE'}\n"
                f"  auxiliary_assumptions: {', '.join(cand.auxiliary_assumptions) or 'NONE'}\n"
                f"  forward_program:\n{cand.model_program_code}"
            )

        block = self.evolve_registry.get_latest(ctx, "m2.adversary.system") if self.evolve_registry else None
        system_prompt = block.content if block and block.version > 1 else M2_ADVERSARY_SYSTEM_PROMPT
        probability_table = probe_evidence(dedup_report.probe, probe_dists, alias_map)
        user_prompt = (
            "审查下列匿名候选假设群是否具备进入 M3 实验设计的前提。\n"
            "注意：确定性沙盒已验证代码可执行性、先验下限(>=0.05)与去重；M2 锚定探针故意限制在 <=12 行，"
            "完整实验矩阵、阈值加密采样与样本量设计由 M3 负责，请勿因此阻断。\n"
            f"T0 锁定研究范围：人群={charter.scope.population} | 场景={charter.scope.scenario}\n"
            f"M1 界定子问题：{objective.problem_statement}\n"
            f"组内探针可区分性预警：{'; '.join(dedup_report.warnings) or '无'}\n\n"
            f"轻量锚定探针与实际预测：{probability_table}\n\n"
            "匿名候选假设列表：\n" + "\n\n".join(blocks)
        )
        if previous:
            checklist = "\n".join(
                f"- [{f.candidate_alias}] ({f.category}): {f.message}（期望修改：{f.suggestion}）"
                for f in previous.blockers.values()
            )
            user_prompt += (
                f"\n\n【复核提醒】上一稿已针对以下高杠杆问题做了修订，请判断这些问题是否已实质修复：\n{checklist}\n"
                "若已修复请给 verdict=PASS 或 MINOR_NOTES；仅当上述核心硬伤仍明显未解决时才保留 HIGH。"
            )

        class CritiqueValidation(AdversarialCritiqueDraft):
            @model_validator(mode="after")
            def check_aliases(self):
                if any(f.candidate_alias not in alias_map for f in self.findings):
                    raise ValueError(f"candidate_alias 必须属于 {sorted(alias_map)}。")
                if any(f.severity == "HIGH" and (not f.message.strip() or not f.suggestion.strip()) for f in self.findings):
                    raise ValueError("每个 HIGH 阻断问题必须填写具体的 message 与 suggestion。")
                return self

        response = await self.llm.privileged.complete_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_cls=CritiqueValidation,
            call_tag="m2_adversary",
        )
        # Enforce V3 boundary: only core scientific flaws can block M2 preregistration;
        # moderator/assumption suggestions are automatically downgraded to MEDIUM advisory notes.
        normalized: List[CritiqueFinding] = []
        for f in response.findings[:6]:
            sev = f.severity
            if sev == "HIGH" and f.category not in CORE_BLOCKER_CATEGORIES:
                sev = "MEDIUM"
            item = CritiqueFinding(**f.model_dump(exclude={"severity"}), severity=sev)
            item.issue_id = issue_id(alias_map[f.candidate_alias], item)
            normalized.append(item)
        has_high = any(f.severity == "HIGH" for f in normalized)
        verdict = "MAJOR_REVISION_REQUIRED" if has_high else ("MINOR_NOTES" if normalized else "PASS")
        return AdversarialCritiqueReport(
            verdict=verdict,
            findings=normalized,
            alias_map=alias_map,
            summary=response.summary,
        )
