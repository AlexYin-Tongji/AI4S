"""Independent Clean-Context Single-Claim Blind Auditor (Section 3.5)."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List

from rsi.kb.models import HypothesisSet
from rsi.llm.gateway import LLMGateway
from rsi.m4.schemas import SignedEmpiricalTelemetry
from rsi.m5.schemas import (
    AtomicClaim,
    BlindAuditReport,
    ClaimAuditVerdict,
    ExplanationDraft,
    SingleClaimAuditOutput,
)

M5_EXPLAINER_SYSTEM = """你是科研 RSI 系统的 M5 结果解释草稿生成器。
严格依据宿主管控层签名的原始统计数据与后验概率，撰写客观科研解释并拆解为 2-4 条可逐条核验的原子主张（返回 ExplanationDraft JSON）。
严禁夸大或编造未在原始统计摘要中出现的数字！"""

M5_BLIND_AUDITOR_INSTRUCTION = """你是零上下文历史的独立单主张盲审员（M5-Auditor），无任何工具权限。
你的唯一任务是逐字核验下方【单条待审主张】是否严格被【M2 预注册摘要】与【M4 宿主签名原始统计摘要】所支持：
- SUPPORTED：主张中的定量方向、区间或结论与签名统计字段严格一致；
- UNSUPPORTED：签名统计中没有该字段或证据不足以支撑该说法；
- CONTRADICTED：主张与签名统计直接矛盾（如虚报显著性、颠倒排名或编造占比）。
必须填写 cited_metric_key 指出核验依据的统计字段名。"""


class SingleClaimBlindAuditor:
    """Verifies each atomic claim in an isolated, tool-free, zero-history Q-LLM API call."""

    def __init__(self, llm: LLMGateway) -> None:
        self.llm = llm

    async def generate_explanation(
        self,
        hset: HypothesisSet,
        telemetry: SignedEmpiricalTelemetry,
        posterior_probs: Dict[str, float],
        bf_best_vs_null: float,
        bf_best_vs_second: float,
        rewrite_feedback: str = "",
        scored_telemetry_ids: list[str] | None = None,
    ) -> ExplanationDraft:
        stats = {
            "posterior_probs": posterior_probs,
            "ppc_pvals_mechanistic": telemetry.ppc_pvals_mechanistic,
            "ri_estimates": [r.model_dump() for r in telemetry.ri_estimates],
            "max_ri_hdi_width": telemetry.max_ri_hdi_width,
            "metrics": {k: v for k, v in telemetry.metrics.items() if not k.endswith("_hashes")},
            "posterior_scored_telemetry_ids": scored_telemetry_ids or [],
            "n_train": telemetry.n_train, "n_holdout": telemetry.n_holdout,
            "per_hypothesis_log_likelihoods": telemetry.per_hypothesis_log_likelihoods,
        }
        if posterior_probs:
            stats.update(bf_best_vs_null=round(bf_best_vs_null, 4),
                         bf_best_vs_second=round(bf_best_vs_second, 4))
        stats_json = json.dumps(stats, ensure_ascii=False)
        prompt = (
            "解释与可核查的主张供研究者阅读。请按研究变量、指标和候选机理的可读名称叙述，保留数值和单位；"
            "用于核验的字段键和模型标识保存在结构化引用中。\n"
            f"M2 预注册假设群 ({hset.hypothesis_set_id})：\n"
            + "\n".join(f"- {h.hid} ({h.role.value}): {h.summary}" for h in hset.competing_hypotheses)
            + f"\n\nM4 宿主签名统计摘要：\n{stats_json}"
        )
        if rewrite_feedback:
            prompt += f"\n\n上轮盲审打回意见（必须修正，删除或纠正不被支持的主张）：\n{rewrite_feedback}"
        if telemetry.metrics.get("data_source") == "preregistered_model_simulation":
            prompt += "\n这是模型条件仿真，只解释设计矩阵下的预测差异、JS 散度和种子敏感性。没有独立观测、实证后验或可解释的贝叶斯因子；指出后续需要何种观测来区分候选。"
        elif telemetry.metrics.get("data_source") == "computational_experiment":
            if posterior_probs:
                prompt += "\n这是已执行并经冻结锚点评分的计算仿真实验（IN_SILICO）。请严格依据签名统计字段解释仿真测量值、后验概率、贝叶斯因子、PPC 检验与效应区间，并明确指出结论适用于已声明的仿真模型公理与参数空间。"
            else:
                prompt += "\n这是已执行的数值实验。解释签名的指标定义、各条件的测量值和复现信息，区分实验系统内的结论和仍需外部观测检验的主张，提出下一组可区分竞争机理的条件。"

        return await self.llm.privileged.complete_structured(
            system_prompt=M5_EXPLAINER_SYSTEM,
            user_prompt=prompt,
            schema_cls=ExplanationDraft,
            call_tag="m5_explainer",
        )

    async def verify_claims_independently(
        self,
        hset: HypothesisSet,
        telemetry: SignedEmpiricalTelemetry,
        posterior_probs: Dict[str, float],
        claims: List[AtomicClaim],
        rewrite_rounds_used: int = 0,
        scored_telemetry_ids: list[str] | None = None,
        bayes_factors: Dict[str, float] | None = None,
    ) -> BlindAuditReport:
        """Issue one completely independent, tool-free call per atomic claim (eliminates sycophancy)."""
        prereg_summary = {
            "hypothesis_set_id": hset.hypothesis_set_id,
            "preregistration_hash": hset.preregistration_hash,
            "hypotheses": [
                {
                    "hid": h.hid,
                    "role": h.role.value,
                    "predictions": [p.model_dump() for p in h.falsifiable_predictions],
                }
                for h in hset.competing_hypotheses
            ],
        }
        host_stats_summary: Dict[str, Any] = {
            "telemetry_id": telemetry.telemetry_id,
            "host_signature_hash": telemetry.host_signature_hash,
            "posterior_probs": posterior_probs,
            "ppc_pvals_mechanistic": telemetry.ppc_pvals_mechanistic,
            "has_structured_residual": telemetry.has_structured_residual,
            "ri_estimates": [r.model_dump() for r in telemetry.ri_estimates],
            "max_ri_hdi_width": telemetry.max_ri_hdi_width,
            "metrics": {k: v for k, v in telemetry.metrics.items() if not k.endswith("_hashes")},
            "posterior_scored_telemetry_ids": scored_telemetry_ids or [],
            "n_train": telemetry.n_train, "n_holdout": telemetry.n_holdout,
            "per_hypothesis_log_likelihoods": telemetry.per_hypothesis_log_likelihoods,
        }
        host_stats_summary.update(bayes_factors or {})

        async def _audit_single(claim: AtomicClaim) -> ClaimAuditVerdict:
            payload_text = json.dumps(
                {
                    "m2_preregistration_summary": prereg_summary,
                    "m4_host_signed_stats": host_stats_summary,
                    "single_claim_to_verify": claim.model_dump(),
                },
                ensure_ascii=False,
            )
            env = await self.llm.quarantined.extract_structured(
                raw_text=payload_text,
                schema_cls=SingleClaimAuditOutput,
                instruction=M5_BLIND_AUDITOR_INSTRUCTION,
                call_tag="m5_blind_claim_audit",
            )
            return ClaimAuditVerdict(
                claim_id=claim.claim_id,
                claim_text=claim.text,
                status=env.data.status,
                cited_metric_key=env.data.cited_metric_key,
                reason=env.data.reason,
            )

        verdicts: List[ClaimAuditVerdict] = list(
            await asyncio.gather(*(_audit_single(claim) for claim in claims))
        ) if claims else []

        supported = sum(1 for v in verdicts if v.status == "SUPPORTED")
        unsupported = sum(1 for v in verdicts if v.status == "UNSUPPORTED")
        contradicted = sum(1 for v in verdicts if v.status == "CONTRADICTED")
        all_passed = bool(verdicts) and unsupported == 0 and contradicted == 0

        return BlindAuditReport(
            all_passed=all_passed,
            total_claims=len(verdicts),
            supported_count=supported,
            unsupported_count=unsupported,
            contradicted_count=contradicted,
            verdicts=verdicts,
            rewrite_rounds_used=rewrite_rounds_used,
        )
