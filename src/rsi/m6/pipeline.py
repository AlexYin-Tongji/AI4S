"""M6 Outer-Loop Meta-Evolution Pipeline (consumes M0_Alignment_Diff, mutates #EVOLVE-BLOCK after Gate)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional

from rsi.anchor.ledger import canonical_hash
from rsi.config import RSISettings
from rsi.evolve.registry import EvolveBlockRegistry
from rsi.evolve.trace_store import MetaTraceStore
from rsi.llm.gateway import LLMGateway
from rsi.m0.prompts import seed_m0_evolve_blocks
from rsi.m1.prompts import seed_m1_evolve_blocks
from rsi.m2.prompts import seed_m2_evolve_blocks
from rsi.m3.prompts import seed_m3_evolve_blocks
from rsi.m6.campaign import CampaignStore
from rsi.m6.evolution_engine import HGMCladeArchive, evaluate_dual_set_gate
from rsi.m6.schemas import (
    BenchmarkEvidence,
    M6CampaignRequest,
    M6CampaignResult,
    M6EpochRequest,
    M6EpochResult,
    MutationProposalDraft,
    ScaffoldArchiveNode,
)
from rsi.types import CallerContext, ModuleRole

M6_MUTATOR_SYSTEM = """你是科研 RSI 系统的 M6 外环元进化策略优化器。
基于历史上积累的 M0_Alignment_Diff（人类修正变量、合并规则、边界口径与剔除信源信号），对指定的 # EVOLVE-BLOCK 提示词/技能模板进行局部靶向改进。
返回 MutationProposalDraft JSON（mutated_content, rationale）。严禁破坏任何冻结锚点规则或删除 CaMeL 安全约束。"""


class DuplicateMutation(ValueError):
    pass


class M6MetaEvolutionPipeline:
    """Epoch-boundary outer-loop RSI engine strictly scoped to # EVOLVE-BLOCK surfaces."""

    def __init__(
        self,
        evolve_db_path: Path,
        llm: Optional[LLMGateway] = None,
    ) -> None:
        self.registry = EvolveBlockRegistry(evolve_db_path)
        seed_m0_evolve_blocks(self.registry)
        seed_m1_evolve_blocks(self.registry)
        seed_m2_evolve_blocks(self.registry)
        seed_m3_evolve_blocks(self.registry)
        self.trace_store = MetaTraceStore(evolve_db_path)
        self.archive = HGMCladeArchive(evolve_db_path)
        self.campaigns = CampaignStore(self.archive)
        self.llm = llm

    @classmethod
    def from_settings(
        cls,
        settings: RSISettings,
        llm: Optional[LLMGateway] = None,
    ) -> "M6MetaEvolutionPipeline":
        return cls(
            evolve_db_path=settings.data_dir / "meta_evolution.sqlite3",
            llm=llm or LLMGateway.from_settings(settings),
        )

    async def run_epoch(self, req: Optional[M6EpochRequest] = None) -> M6EpochResult:
        result = await self._propose_epoch(req or M6EpochRequest())
        with self.archive.connect() as conn:
            self._save_epoch(conn, result)
        return result

    async def _propose_epoch(self, run_req: M6EpochRequest, history: str = "") -> M6EpochResult:
        m6_ctx = CallerContext(role=ModuleRole.M6)
        if self.llm is None:
            raise ValueError("生成外环候选需要配置真实模型。")

        # 1. Ensure current # EVOLVE-BLOCK root exists in HGM archive
        current_block = self.registry.get_latest(m6_ctx, run_req.target_block_id)
        if current_block is None:
            raise KeyError(f"未找到可进化块 # EVOLVE-BLOCK: {run_req.target_block_id}")
        diffs = self.trace_store.list_m0_diffs()[-10:]
        m5_traces = self.trace_store.list_m5_traces()[-10:]
        if not (diffs or m5_traces):
            raise ValueError("尚无 M0 人工校准或 M5 内环审计记录可用于生成外环候选。")

        root_id = f"root_{run_req.target_block_id.replace('.', '_')}"
        existing_nodes = self.archive.list_nodes(block_id=run_req.target_block_id)
        if not existing_nodes:
            self.archive.add_node(
                ScaffoldArchiveNode(
                    node_id=root_id,
                    parent_id=None,
                    block_id=run_req.target_block_id,
                    module=current_block.module,
                    content=current_block.content,
                    score=0.0,  # neutral origin for cumulative HGM productivity
                    promoted=True,
                )
            )

        # 2. HGM Clade Metaproductivity parent selection
        rankings = self.archive.rank_parents_hgm(block_id=run_req.target_block_id)
        parent_rank = rankings[0]
        all_nodes = {n.node_id: n for n in self.archive.list_nodes(block_id=run_req.target_block_id)}
        parent_node = all_nodes[parent_rank.node_id]
        deployed_node = all_nodes.get(current_block.metadata.get("candidate_node_id", root_id))

        # 3. Gather M0_Alignment_Diff & M5 InnerLoopDiagnosticTrace signals from MetaTraceStore
        diff_summary = "\n".join(
            f"- proj={d.project_id}, F1={d.alignment_f1}, rounds={d.revision_rounds}, "
            f"v_add={d.v_add}, v_del={d.v_del}, "
            f"v_merge={[f'{m.merged_from}->{m.merged_into}' for m in d.v_merge]}, s_ban={len(d.s_ban)}"
            for d in diffs
        )
        m5_summary = "\n".join(
            f"- proj={t.project_id}, verdict={t.verdict}, KL={t.realized_kl_bits:.3f}, "
            f"BF_conflict={t.max_bf_conflict_rmap:.2f}, blind_audit={t.blind_audit_passed}, anomaly={t.anomaly_recorded}"
            for t in m5_traces
        )

        # 4. Generate targeted mutation for # EVOLVE-BLOCK
        proposal = await self.llm.privileged.complete_structured(
            system_prompt=M6_MUTATOR_SYSTEM,
            user_prompt=(
                f"目标 # EVOLVE-BLOCK: {run_req.target_block_id} (module={current_block.module})\n"
                f"父节点内容（{parent_node.node_id}, score={parent_node.score:.3f}）：\n"
                f"---\n{parent_node.content}\n---\n\n"
                f"近期人类对齐信号 M0_Alignment_Diff：\n{diff_summary or '（暂无 M0 校准记录）'}\n\n"
                f"近期 M5 内环跨轮诊断轨迹（校准误差/异常/盲审拦截）：\n{m5_summary or '（暂无 M5 内环轨迹）'}\n{history}"
            ),
            schema_cls=MutationProposalDraft,
            call_tag="m6_mutator",
        )

        content = proposal.mutated_content.strip()
        if not content or content in {current_block.content.strip(), parent_node.content.strip()}:
            raise DuplicateMutation("模型返回了空内容或未修改当前策略。")
        cand_node = ScaffoldArchiveNode(
            parent_id=parent_node.node_id,
            block_id=run_req.target_block_id,
            module=current_block.module,
            content=content,
        )
        result = M6EpochResult(
            target_block_id=run_req.target_block_id,
            selected_parent_id=parent_node.node_id,
            candidate_node=cand_node,
            clade_rankings=rankings,
            status="AWAITING_BENCHMARK",
            baseline_hash=current_block.content_hash,
            baseline_version=current_block.version,
            baseline_scaffold_score=deployed_node.score if deployed_node and deployed_node.score is not None else 0.0,
            candidate_hash=canonical_hash({"block_id": current_block.block_id, "content": content}),
            delta_min_gain=run_req.delta_min_gain,
            delta_tol=run_req.delta_tol,
            promoted_to_registry=False,
            m0_diffs_consumed=len(diffs),
            m5_traces_consumed=len(m5_traces),
            rationale=proposal.rationale,
        )
        return result

    @staticmethod
    def _save_epoch(conn: sqlite3.Connection, result: M6EpochResult) -> None:
        conn.execute("INSERT INTO m6_epochs(epoch_id, result_json) VALUES (?,?)",
                     (result.epoch_id, result.model_dump_json()))
        conn.execute("UPDATE m6_scaffold_archive SET visits=visits+1 WHERE node_id=?", (result.selected_parent_id,))

    def get_campaign(self, campaign_id: str) -> M6CampaignResult:
        return self.campaigns.get(campaign_id)

    def list_campaigns(self) -> list[M6CampaignResult]:
        return self.campaigns.list()

    def stop_campaign(self, campaign_id: str) -> M6CampaignResult:
        return self.campaigns.stop(campaign_id)

    async def start_campaign(self, request: M6CampaignRequest) -> M6CampaignResult:
        if self.registry.get_latest(CallerContext(role=ModuleRole.M6), request.target_block_id) is None:
            raise KeyError(f"未找到可进化块：{request.target_block_id}")
        return await self.advance_campaign(self.campaigns.start(request))

    async def advance_campaign(self, campaign_id: str, evidence: Optional[BenchmarkEvidence] = None) -> M6CampaignResult:
        cfg = self.campaigns.request(campaign_id)  # Validate ID before using it in the lock path.
        with self.campaigns.generation_lock(campaign_id):
            campaign = self.get_campaign(campaign_id)
            if evidence:
                matching = next((e for e in reversed(campaign.epochs) if e.candidate_hash == evidence.candidate_hash
                                 and e.baseline_hash == evidence.baseline_hash), None)
                if matching is None:
                    raise ValueError("评测报告的候选或基线哈希与本外环的候选不匹配。")
                if matching.status != "SUPERSEDED":
                    self.evaluate_epoch(matching.epoch_id, evidence)
                campaign = self.get_campaign(campaign_id)
            if campaign.status == "AWAITING_BENCHMARK":
                self._retire_stale_epoch(campaign)
                campaign = self.get_campaign(campaign_id)
            while campaign.status == "READY":
                comparisons = [
                    f"- {e.status}：{e.rationale}；评测结果：{e.gate_report.model_dump_json() if e.gate_report else e.status}；"
                    f"候选内容：{e.candidate_node.content[:1500]}" for e in campaign.epochs[-4:]
                ]
                if campaign.skipped_epochs:
                    comparisons.append("重复提案已跳过，请改进不同的具体缺陷。")
                history = "此前外环试验，请结合真实评测修正下一版：\n" + "\n".join(comparisons) if comparisons else ""
                try:
                    epoch = await self._propose_epoch(cfg, history)
                    if any(prior.candidate_hash == epoch.candidate_hash for prior in campaign.epochs):
                        raise DuplicateMutation("与本计划此前的候选内容相同。")
                    skipped_reason = ""
                except DuplicateMutation as exc:
                    epoch, skipped_reason = None, str(exc)
                except Exception as exc:
                    self.campaigns.record_error(campaign_id, str(exc) or type(exc).__name__)
                    return self.get_campaign(campaign_id)
                with self.archive.connect() as db:
                    db.execute("BEGIN IMMEDIATE")
                    status = db.execute("SELECT status FROM m6_campaigns WHERE campaign_id=?", (campaign_id,)).fetchone()[0]
                    if status == "READY":  # STOP from another client may have arrived during the model call.
                        ordinal = campaign.attempted_epochs + 1
                        db.execute("INSERT INTO m6_campaign_rounds(campaign_id,ordinal,epoch_id,reason) VALUES(?,?,?,?)",
                                   (campaign_id, ordinal, epoch.epoch_id if epoch else None, skipped_reason))
                        if epoch:
                            self._save_epoch(db, epoch)
                            db.execute("UPDATE m6_campaigns SET status='AWAITING_BENCHMARK',last_error='' "
                                       "WHERE campaign_id=?", (campaign_id,))
                        else:
                            self.campaigns.ready_or_exhausted(db, campaign_id, skipped_reason)
                campaign = self.get_campaign(campaign_id)
            return campaign

    def _retire_stale_epoch(self, campaign: M6CampaignResult) -> None:
        pending = campaign.epochs[-1]
        with self.archive.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            value = db.execute("SELECT result_json FROM m6_epochs WHERE epoch_id=?", (pending.epoch_id,)).fetchone()[0]
            current = M6EpochResult.model_validate_json(value)
            if current.status == "AWAITING_BENCHMARK":
                self._supersede_if_needed(db, current, campaign.campaign_id)

    def _supersede_if_needed(self, db: sqlite3.Connection, epoch: M6EpochResult, campaign_id: str) -> bool:
        block = db.execute(
            "SELECT version, content_hash FROM evolve_blocks WHERE block_id=? ORDER BY version DESC LIMIT 1",
            (epoch.target_block_id,),
        ).fetchone()
        if block and block["version"] == epoch.baseline_version and block["content_hash"] == epoch.baseline_hash:
            return False
        epoch.status = "SUPERSEDED"
        db.execute("UPDATE m6_epochs SET result_json=? WHERE epoch_id=?", (epoch.model_dump_json(), epoch.epoch_id))
        self.campaigns.ready_or_exhausted(db, campaign_id, "候选评测的基线已更新。")
        return True

    def list_epochs(self) -> list[M6EpochResult]:
        with self.archive.connect() as conn:
            rows = conn.execute("SELECT result_json FROM m6_epochs ORDER BY rowid DESC").fetchall()
        return [M6EpochResult.model_validate_json(row["result_json"]) for row in rows]

    def evaluate_epoch(self, epoch_id: str, evidence: BenchmarkEvidence) -> M6EpochResult:
        """Import an independent paired evaluation. Gate, archive and registry commit together."""
        evidence_hash = canonical_hash(evidence.model_dump(mode="json"))
        with self.archive.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT result_json FROM m6_epochs WHERE epoch_id=?", (epoch_id,)).fetchone()
            if row is None:
                raise KeyError(f"未找到外环候选纪元 {epoch_id}")
            result = M6EpochResult.model_validate_json(row["result_json"])
            if result.evidence_hash == evidence_hash:
                return result
            if result.status != "AWAITING_BENCHMARK":
                raise ValueError("该候选已完成评测，评测记录已锁定。")
            owner = conn.execute("SELECT c.campaign_id,c.status FROM m6_campaigns c JOIN m6_campaign_rounds r "
                                 "ON c.campaign_id=r.campaign_id WHERE r.epoch_id=?", (epoch_id,)).fetchone()
            if owner and owner["status"] == "STOPPED":
                raise ValueError("此外环已由用户停止，禁止继续晋级候选。")
            if evidence.candidate_hash != result.candidate_hash or evidence.baseline_hash != result.baseline_hash:
                raise ValueError("评测报告的候选或基线哈希与本纪元不符。")
            if owner and self._supersede_if_needed(conn, result, owner["campaign_id"]):
                return result
            report = evaluate_dual_set_gate(evidence.scores, result.delta_min_gain, result.delta_tol)
            result.candidate_node.score = result.baseline_scaffold_score + report.d_in_mean_delta
            result.candidate_node.promoted = report.passed
            result.gate_report = report
            result.evaluation_ref = evidence.evaluation_ref
            result.suite_version = evidence.suite_version
            result.evidence_hash = evidence_hash
            result.promoted_to_registry = report.passed
            result.status = "PROMOTED" if report.passed else "REJECTED"
            if report.passed:
                version = self.registry.update_block(
                    ctx=CallerContext(role=ModuleRole.M6),
                    block_id=result.target_block_id,
                    module=result.candidate_node.module,
                    new_content=result.candidate_node.content,
                    metadata={
                        "epoch_id": epoch_id,
                        "baseline_hash": result.baseline_hash,
                        "parent_node_id": result.selected_parent_id,
                        "candidate_node_id": result.candidate_node.node_id,
                        "candidate_hash": result.candidate_hash,
                        "evaluation_ref": evidence.evaluation_ref,
                        "evidence_hash": evidence_hash,
                        "d_in_mean_delta": report.d_in_mean_delta,
                        "rationale": result.rationale,
                    },
                    expected_version=result.baseline_version,
                    connection=conn,
                )
                result.new_registry_version = version.version
            self.archive.add_node(result.candidate_node, connection=conn)
            conn.execute(
                "UPDATE m6_epochs SET result_json=?, evidence_json=? WHERE epoch_id=?",
                (result.model_dump_json(), evidence.model_dump_json(), epoch_id),
            )
            if owner:
                self.campaigns.ready_or_exhausted(conn, owner["campaign_id"])
        return result
