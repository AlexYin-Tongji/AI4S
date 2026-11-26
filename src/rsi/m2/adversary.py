"""Clean-Context Anonymous Adversarial Critic for M2 Candidate Hypotheses."""

from __future__ import annotations

from typing import Dict, List

from rsi.evolve.registry import EvolveBlockRegistry
from rsi.kb.models import ResearchProgramCharter
from rsi.llm.gateway import LLMGateway
from rsi.m1.schemas import InquiryObjective
from rsi.m2.prompts import M2_ADVERSARY_SYSTEM_PROMPT
from rsi.m2.schemas import (
    AdversarialCritiqueDraft,
    AdversarialCritiqueReport,
    DedupReport,
    HypothesisDraftItem,
)
from rsi.types import CallerContext


class AdversarialCritic:
    """Audits anonymized Candidate A/B/C hypotheses in an isolated clean LLM context."""

    def __init__(self, llm: LLMGateway, evolve_registry: EvolveBlockRegistry) -> None:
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
    ) -> AdversarialCritiqueReport:
        # Anonymize hypotheses so the critic judges scientific substance rather than generator framing
        alias_map: Dict[str, str] = {}
        blocks: List[str] = []
        for idx, cand in enumerate(candidates):
            alias = f"Candidate_{chr(65 + idx)}"
            alias_map[alias] = cand.hid
            preds = "; ".join(
                f"{p.metric}: {p.severe_falsification_rule}" for p in cand.falsifiable_predictions
            )
            blocks.append(
                f"[{alias}] role={cand.role.value} | prior_weight={cand.prior_weight:.3f}\n"
                f"  summary: {cand.summary}\n"
                f"  falsifiable_predictions: {preds or 'NONE'}\n"
                f"  auxiliary_assumptions: {', '.join(cand.auxiliary_assumptions) or 'NONE'}\n"
                f"  baseline_marginals: {cand.baseline_marginals}\n"
                f"  probe_predictive_dist: {probe_dists.get(cand.hid, [])}"
            )

        block = self.evolve_registry.get_latest(ctx, "m2.adversary.system")
        system_prompt = block.content if block else M2_ADVERSARY_SYSTEM_PROMPT
        user_prompt = (
            f"T0 锁定研究范围：人群={charter.scope.population} | 场景={charter.scope.scenario}\n"
            f"M1 界定子问题：{objective.problem_statement}\n"
            f"M1 提示的疑似调节/混杂线索：{', '.join(objective.suspected_latent_moderators) or '无'}\n"
            f"组内探针可区分性预警：{'; '.join(dedup_report.warnings) or '无'}\n\n"
            "匿名候选假设列表：\n" + "\n\n".join(blocks)
        )

        draft = await self.llm.privileged.complete_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_cls=AdversarialCritiqueDraft,
            call_tag="m2_adversary",
        )
        return AdversarialCritiqueReport(
            verdict=draft.verdict,
            findings=draft.findings,
            alias_map=alias_map,
            summary=draft.summary,
        )
