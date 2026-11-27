"""M3 LLM Candidate Design Proposer & Signed Protocol Pipeline."""

from __future__ import annotations

import sqlite3
import json
import ast
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from rsi.anchor.ledger import canonical_hash
from rsi.config import RSISettings
from rsi.evolve.registry import EvolveBlockRegistry
from rsi.kb.manager import KnowledgeBase
from rsi.kb.models import HypothesisSet
from rsi.llm.gateway import LLMGateway
from rsi.m1.pipeline import CharterNotLockedError
from rsi.m1.schemas import InquiryObjective
from rsi.m1.stagnation import StagnationTracker
from rsi.m2.adversary import accepted_review
from rsi.m2.prior_sandbox import read_preregistered_program
from rsi.m3.boed_engine import DualTrackBOEDEngine
from rsi.m3.computational import ComputationalExperiment, PythonExperiment, semantic_program
from rsi.m3.prompts import M3_PROPOSER_SYSTEM_PROMPT, M3_SKILL_LIBRARY_DEFAULT, seed_m3_evolve_blocks
from rsi.m3.schemas import DesignCandidateBatch, M3RunRequest, RejectedExperimentDesigns, SignedEmpiricalProtocol
from rsi.types import CallerContext, ModuleRole

M3_STREAM = "M3_DESIGN"


class MissingPreregistrationError(RuntimeError):
    """Raised when M3 is invoked without a preregistered T2 HypothesisSet."""


class NoFeasibleDesignError(RuntimeError):
    """Raised when no candidate design passes deterministic safety & budget constraints."""
    def __init__(self, message: str, designs: Optional[RejectedExperimentDesigns] = None, reason_kind: str = "invalid"):
        super().__init__(message)
        self.designs = designs
        self.reason_kind = reason_kind


def _design_fingerprint(design, dataset_sha):
    if "python_experiment" in design.execution_spec:
        spec = PythonExperiment.model_validate(design.execution_spec["python_experiment"])
        source = {name:ast.dump(ast.parse(code), include_attributes=False) for name,code in spec.files.items()}
        params = sorted(sorted(c.parameters.items()) for c in spec.conditions)
        return canonical_hash(["python_files", spec.scoring_mode, spec.mechanism_ids, source, params, spec.data_columns, spec.data_rows, dataset_sha])
    experiment = design.execution_spec.get("computational_experiment")
    if experiment is not None:
        inputs = semantic_program(ComputationalExperiment.model_validate(experiment))
        return canonical_hash(["numerical_experiment", inputs, dataset_sha])
    if design.channel == "OFFLINE_DATA_QUERY":
        return canonical_hash(["observed_choices", dataset_sha])
    return canonical_hash([design.channel, design.design_matrix, design.execution_spec.get("input_columns")])


def verify_preregistration(kb: KnowledgeBase, hset: HypothesisSet) -> None:
    if not accepted_review(hset):
        raise MissingPreregistrationError("此组候选缺少覆盖全部机理的通过审查记录。请先回到 M2 修订并重新预注册。")
    records = kb.ledger.list_events(stream="T2")
    record = next((e for e in records if e.event_type == "PREREGISTER_HYPOTHESIS_SET"
                   and e.payload.get("hypothesis_set_id") == hset.hypothesis_set_id), None)
    if not record or not hset.preregistration_hash:
        raise MissingPreregistrationError("预注册签名缺少对应的 T2 不可变账本记录。")
    signed = HypothesisSet.model_validate(record.payload)
    # Audit scores are the only fields appended after preregistration.
    if signed.model_dump(exclude={"audit_scores"}) != hset.model_dump(exclude={"audit_scores"}):
        raise MissingPreregistrationError("候选模型、探针或审查内容与 T2 原始预注册记录不符。")


class ProtocolStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS m3_protocols (
                    protocol_id TEXT PRIMARY KEY,
                    hypothesis_set_id TEXT NOT NULL,
                    protocol_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def save(self, proto: SignedEmpiricalProtocol) -> SignedEmpiricalProtocol:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO m3_protocols (
                    protocol_id, hypothesis_set_id, protocol_hash, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    proto.protocol_id,
                    proto.hypothesis_set_id,
                    proto.protocol_hash,
                    proto.model_dump_json(),
                    proto.created_at,
                ),
            )
        return proto

    def list_protocols(self) -> List[SignedEmpiricalProtocol]:
        with self._connect() as conn:
            rows = conn.execute("SELECT payload_json FROM m3_protocols ORDER BY rowid ASC").fetchall()
        return [SignedEmpiricalProtocol.model_validate_json(r["payload_json"]) for r in rows]

    def get_latest(self) -> Optional[SignedEmpiricalProtocol]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM m3_protocols ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
        return SignedEmpiricalProtocol.model_validate_json(row["payload_json"]) if row else None


class M3DesignSelectionPipeline:
    """Orchestrates Module 3: LLM proposes K candidate designs -> Deterministic BOED engine picks xi*."""

    def __init__(
        self,
        kb: KnowledgeBase,
        llm: LLMGateway,
        evolve_registry: EvolveBlockRegistry,
    ) -> None:
        self.kb = kb
        self.llm = llm
        self.evolve_registry = evolve_registry
        seed_m3_evolve_blocks(self.evolve_registry)

        self.m1_tracker = StagnationTracker(self.kb.db_path)
        self.protocol_store = ProtocolStore(self.kb.db_path)
        self.boed = DualTrackBOEDEngine(self.kb.project_dir)

    @classmethod
    def from_settings(
        cls,
        settings: RSISettings,
        project_id: str,
        llm: Optional[LLMGateway] = None,
    ) -> "M3DesignSelectionPipeline":
        proj_dir = settings.project_dir(project_id)
        kb = KnowledgeBase(project_id=project_id, project_dir=proj_dir)
        evolve_db = settings.data_dir / "meta_evolution.sqlite3"
        return cls(
            kb=kb,
            llm=llm or LLMGateway.from_settings(settings),
            evolve_registry=EvolveBlockRegistry(evolve_db),
        )

    def _resolve_hset_and_objective(
        self,
        ctx: CallerContext,
        hypothesis_set_id: Optional[str],
    ) -> tuple[HypothesisSet, InquiryObjective]:
        hsets = self.kb.t2.list_hypothesis_sets(ctx)
        if not hsets:
            raise MissingPreregistrationError("T2 账本中尚无已预注册的竞争假设群，请先运行 M2。")
        if hypothesis_set_id:
            matches = [h for h in hsets if h.hypothesis_set_id == hypothesis_set_id]
            if not matches:
                raise MissingPreregistrationError(f"未找到 HypothesisSet: {hypothesis_set_id}")
            hset = matches[0]
        else:
            hset = hsets[-1]
        verify_preregistration(self.kb, hset)

        objectives = self.m1_tracker.list_objectives()
        obj = next((o for o in objectives if o.objective_id == hset.parent_objective_id), None)
        if (obj is None or obj.objective_hash != hset.parent_objective_hash or
                canonical_hash(obj.model_dump(mode="json", exclude={"objective_hash", "created_at"})) != obj.objective_hash):
            raise MissingPreregistrationError("缺少该预注册引用的 M1 InquiryObjective。")
        return hset, obj

    def _load_latest_posterior_particles(
        self,
        hypothesis_set_id: str,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Read latest M4 Laplace posterior mean/cov for sequential BOED adaptation (Track B)."""
        try:
            with sqlite3.connect(self.kb.db_path) as conn:
                conn.row_factory = sqlite3.Row
                exists = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='m4_telemetry'"
                ).fetchone()
                if not exists:
                    return None, None
                rows = conn.execute(
                    "SELECT payload_json FROM m4_telemetry WHERE status = 'EXECUTED' ORDER BY rowid DESC LIMIT 5"
                ).fetchall()
            import json as _json

            for row in rows:
                data = _json.loads(row["payload_json"])
                if data.get("hypothesis_set_id") != hypothesis_set_id:
                    continue
                metrics = data.get("metrics", {})
                mean_vec = metrics.get("beta_posterior_mean")
                cov_mat = metrics.get("beta_posterior_cov")
                if isinstance(mean_vec, list) and isinstance(cov_mat, list) and len(mean_vec) >= 1:
                    mu = np.asarray(mean_vec, dtype=float)
                    cov = np.asarray(cov_mat, dtype=float)
                    if cov.shape == (len(mu), len(mu)):
                        rng = np.random.default_rng(101)
                        samples = rng.multivariate_normal(mean=mu, cov=cov + 1e-6 * np.eye(len(mu)), size=120)
                        return samples, cov
        except Exception:
            pass
        return None, None

    async def run(self, req: Optional[M3RunRequest] = None) -> SignedEmpiricalProtocol:
        run_req = req or M3RunRequest()
        m3_ctx = CallerContext(role=ModuleRole.M3)

        if not self.kb.t0.is_locked():
            raise CharterNotLockedError("T0 Charter 未锁定，禁止运行 M3。")
        hset, objective = self._resolve_hset_and_objective(m3_ctx, run_req.hypothesis_set_id)
        # The host exposes only file identifiers and column names to the designer.
        entries = self.kb.vault.list_entries(CallerContext(role=ModuleRole.ANCHOR))
        datasets = {e.dataset_id: e.columns for e in entries if e.file_format == "csv"}
        dataset_hashes = {e.dataset_id: e.sha256 for e in entries}
        catalog = {e.dataset_id: {"columns":e.columns, "rows":e.row_count,
                   "source_kind":getattr(e, "source_kind", "user_upload"),
                   "mapping":getattr(e,"column_mapping",{}),"units":getattr(e,"column_units",{}),
                   "description":e.description} for e in entries if e.file_format == "csv"}
        allowed = list(objective.allowed_empirical_channels)
        executable = [ch for ch in allowed if ch == "CODE_SIM_SANDBOX" or
                      (ch == "OFFLINE_DATA_QUERY" and datasets)]
        if not executable:
            raise NoFeasibleDesignError(
                "当前研究通道缺少可执行条件。若章程允许观测验证，请挂载真实选择数据 CSV（choice_set_id、chosen、数值属性列）。"
                "问卷通道需要实际作答；仿真比较需在章程中授权。", reason_kind="missing_data"
            )

        sys_block = self.evolve_registry.get_latest(m3_ctx, "m3.proposer.system")
        skill_block = self.evolve_registry.get_latest(m3_ctx, "m3.skill_library")
        # Existing workspaces retain their first installed default seed on disk.
        # Use the current executable contract for defaults and preserve evolved instructions.
        system_prompt = (sys_block.content if sys_block and sys_block.version > 1
                         else M3_PROPOSER_SYSTEM_PROMPT)
        if skill_block and skill_block.version > 1:
            system_prompt += "\n" + skill_block.content
        system_prompt += "\n" + M3_SKILL_LIBRARY_DEFAULT

        hyp_brief = "\n".join(
            f"- {h.hid} ({h.role.value}, p={h.prior_weight:.2f}): {h.summary}\n"
            f"  模型输入和预测定义（预注册源码）：\n{read_preregistered_program(self.kb.project_dir, h)}"
            for h in hset.competing_hypotheses
        )
        history = set()
        previous = {p.protocol_id:p for p in self.protocol_store.list_protocols() if p.hypothesis_set_id == hset.hypothesis_set_id}
        with sqlite3.connect(self.kb.db_path) as conn:
            exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='m4_telemetry'").fetchone()
            rows = conn.execute("SELECT protocol_id,status,payload_json FROM m4_telemetry ORDER BY rowid").fetchall() if exists else []
        last_failure = ""
        for pid,status,body in rows:
            if pid not in previous:
                continue
            previous_design = previous[pid].selected_design
            tel = json.loads(body)
            if status == "EXECUTED":
                history.add(_design_fingerprint(previous_design, tel.get("dataset_sha256")))
                last_failure = ""
            elif status == "PROTOCOL_INFEASIBLE":
                failed_code = previous_design.execution_spec.get("python_experiment") or previous_design.execution_spec.get("computational_experiment")
                last_failure = f"前版诊断：{tel.get('infeasible_reason')}\n" + json.dumps(failed_code,ensure_ascii=False)[:16000]
        projected_m3 = self.kb.projector.project_for_stage(
            m3_ctx,
            "M3_DESIGN",
            focus_node_ids=objective.minimal_sufficient_node_ids,
            focus_edge_ids=objective.minimal_sufficient_edge_ids,
        )
        user_prompt = (
            f"{projected_m3.rendered_prompt}\n\n"
            f"子问题：{objective.problem_statement}\n"
            f"收敛轨道：{objective.convergence_track.value}\n"
            f"当前可执行通道：{', '.join(executable)}\n"
            f"剩余预算：{run_req.budget_remaining:.2f}\n"
            f"已预注册竞争假设群 ({hset.hypothesis_set_id})：\n{hyp_brief}\n"
            f"M2 共享参数空间（变量名、范围与默认基准）：{hset.dedup_summary.get('parameter_space') or '参照探针列顺序'}\n"
            f"M2 预注册锚定探针（变量顺序、单位、条件标签和示例数值）：{hset.dedup_summary.get('probe') or '参照预注册源码'}\n"
            f"可用真实数据集：{catalog}\n"
            "CODE_SIM_SANDBOX 须编写贴合问题的真实计算仿真程序（首选 execution_spec.python_experiment，支持二维列表/支付矩阵/多 Agent 仿真；"
            "标量或一维空间差分方程可用 computational_experiment）。"
            "请让 conditions 与 design_matrix 行一一对应，以便 M4 冻结锚点在多随机种子下对 M2 预注册假设执行确定性评分与统计收敛判决。\n"
            "OFFLINE_DATA_QUERY 长表选择留出计分使用已挂载 dataset_id 和 feature_columns；"
            "通用数值数据分析也可用 python_experiment/computational_experiment + data_columns + dataset_id。\n"
            f"前版实验源码与失败反馈（如有）：{last_failure or '无'}\n附加说明：{run_req.notes or '无'}"
        )

        batch = await self.llm.privileged.complete_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_cls=DesignCandidateBatch,
            call_tag="m3_proposer",
        )
        probe = hset.dedup_summary.get("probe") or {}
        for candidate in batch.candidates:
            candidate.execution_spec["response_mode"] = probe.get("response_mode", "categorical")
            if candidate.execution_spec["response_mode"] == "conditional_binary":
                candidate.execution_spec["binary_outcome_labels"] = probe.get("binary_outcome_labels", ["未发生", "发生"])
            if probe.get("columns"):
                candidate.execution_spec["input_columns"] = probe["columns"]
            labels = candidate.execution_spec.get("row_labels")
            if not (isinstance(labels, list) and len(labels) == len(candidate.design_matrix)
                    and all(isinstance(label, str) for label in labels)):
                candidate.execution_spec["row_labels"] = [f"条件 {i+1}" for i in range(len(candidate.design_matrix))]

        beta_samples, cov_post = self._load_latest_posterior_particles(hset.hypothesis_set_id)
        scored = self.boed.score_candidates(
            ctx=m3_ctx,
            hset=hset,
            candidates=batch.candidates,
            allowed_channels=executable,
            convergence_track=objective.convergence_track,
            budget_remaining=run_req.budget_remaining,
            cost_beta=run_req.cost_beta,
            lambda_prag=run_req.lambda_prag,
            prior_weights_override=run_req.prior_weights_override,
            beta_samples=beta_samples,
            cov_post=cov_post,
        )
        duplicate = False
        missing_data = False
        for item in scored:
            candidate = item.candidate
            if not item.safe:
                continue
            spec = candidate.execution_spec
            dataset_id = spec.get("dataset_id")
            if dataset_id is not None and not isinstance(dataset_id, str):
                item.safe = False
                item.safety_reason = "数据集 ID 必须为字符串。"
                continue
            if "computational_experiment" in spec or "python_experiment" in spec:
                try:
                    if "python_experiment" in spec and "computational_experiment" in spec:
                        raise ValueError("同一实验只能选择一种执行程序。")
                    if "python_experiment" in spec:
                        program = PythonExperiment.model_validate(spec["python_experiment"])
                        if program.scoring_mode == "mechanism_ablation":
                            expected_hids = {h.hid for h in hset.competing_hypotheses}
                            if set(program.mechanism_ids) != expected_hids:
                                raise ValueError("mechanism_ablation 的 mechanism_ids 必须与全部预注册假设 ID 一致。")
                    else:
                        program = ComputationalExperiment.model_validate(spec["computational_experiment"])
                    if set(program.hypothesis_links) - {h.hid for h in hset.competing_hypotheses}:
                        raise ValueError("方程解释中引用了未预注册的竞争机理。")
                    if bool(dataset_id) != bool(program.data_columns) or (dataset_id and dataset_id not in datasets):
                        missing_data = bool(program.data_columns)
                        raise ValueError("数据驱动实验需引用已挂载的 dataset_id 和数值列。")
                    if candidate.channel == "OFFLINE_DATA_QUERY" and not dataset_id:
                        missing_data = True
                        raise ValueError("观测数据分析必须引用真实数据。")
                    if dataset_id and not set(program.data_columns.values()) <= set(datasets[dataset_id]):
                        missing_data = True
                        raise ValueError("模型输入列不在已挂载数据中。")
                    spec["scoring_mode"] = program.scoring_mode
                    spec["condition_design_aligned"] = len(program.conditions) == len(candidate.design_matrix)
                    spec["design_score_basis"] = (
                        "BOED 在与仿真条件对齐的共享参数空间上计算预期信息增益；M4 将以多随机种子运行签名仿真并由冻结锚点确定性评分。"
                    )
                except (TypeError, ValueError) as exc:
                    item.safe = False
                    item.safety_reason = str(exc)[:600]
                    continue
            elif candidate.channel == "OFFLINE_DATA_QUERY":
                spec = candidate.execution_spec
                columns = datasets.get(str(spec.get("dataset_id")), [])
                features = spec.get("feature_columns")
                if not (isinstance(features, list) and len(features) == len(candidate.design_matrix[0])
                        and all(isinstance(name, str) and name in columns for name in features)):
                    missing_data = True
                    item.safe = False
                    item.safety_reason = "协议未指定已挂载数据集，或特征列及模型输入维度不匹配。"
            elif candidate.channel == "CODE_SIM_SANDBOX" and spec.get("experiment_mode") != "registered_predictive_comparison":
                item.safe = False
                item.safety_reason = "计算实验缺少可执行数值方程或 Python 文件。若仅复查先验预测，请显式选择 registered_predictive_comparison。"
            if item.safe and _design_fingerprint(candidate, dataset_hashes.get(dataset_id)) in history:
                duplicate = True
                item.safe = False
                item.safety_reason = "此组假设已执行同一输入与计算方案；重命名或更换种子不能作为新增证据。"
        safe_candidates = [s for s in scored if s.safe]
        if not safe_candidates:
            reasons = "; ".join(f"{s.candidate.design_id}: {s.safety_reason}" for s in scored)
            message = f"候选实验均无法执行：{reasons or '设计器没有返回候选'}"
            rule = ("missing_data" if missing_data else "duplicate" if duplicate else
                    "budget" if scored and all(s.candidate.cost > run_req.budget_remaining for s in scored) else "invalid")
            raise NoFeasibleDesignError(message, RejectedExperimentDesigns(
                hypothesis_set_id=hset.hypothesis_set_id, all_scored_candidates=scored, reason=message
            ), reason_kind=rule)

        winner = safe_candidates[0]
        proto = SignedEmpiricalProtocol(
            project_id=self.kb.project_id,
            parent_objective_id=objective.objective_id,
            hypothesis_set_id=hset.hypothesis_set_id,
            preregistration_hash=hset.preregistration_hash or "",
            convergence_track=objective.convergence_track,
            selected_design=winner.candidate,
            selected_score=winner,
            all_scored_candidates=scored,
            budget_remaining_before=run_req.budget_remaining,
            cost_beta=run_req.cost_beta,
            lambda_prag=run_req.lambda_prag,
        )
        phash = canonical_hash(proto.model_dump(mode="json", exclude={"protocol_hash", "created_at"}))
        signed = proto.model_copy(update={"protocol_hash": phash})

        self.protocol_store.save(signed)
        self.kb.ledger.append(
            stream=M3_STREAM,
            actor_role=ModuleRole.M3.value,
            event_type="SIGN_EMPIRICAL_PROTOCOL",
            payload={
                "protocol_id": signed.protocol_id,
                "hypothesis_set_id": signed.hypothesis_set_id,
                "selected_design_id": signed.selected_design.design_id,
                "channel": signed.selected_design.channel,
                "eig_total_bits": signed.selected_score.eig_total_bits,
                "normalized_utility": signed.selected_score.normalized_utility,
                "cost": signed.selected_design.cost,
                "protocol_hash": signed.protocol_hash,
            },
        )
        return signed
