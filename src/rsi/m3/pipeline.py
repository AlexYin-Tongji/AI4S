"""M3 LLM Candidate Design Proposer & Signed Protocol Pipeline."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import List, Optional

from rsi.anchor.ledger import canonical_hash
from rsi.config import RSISettings
from rsi.evolve.registry import EvolveBlockRegistry
from rsi.kb.manager import KnowledgeBase
from rsi.kb.models import HypothesisSet
from rsi.llm.gateway import LLMGateway
from rsi.m1.pipeline import CharterNotLockedError
from rsi.m1.schemas import InquiryObjective
from rsi.m1.stagnation import StagnationTracker
from rsi.m3.boed_engine import DualTrackBOEDEngine
from rsi.m3.prompts import M3_PROPOSER_SYSTEM_PROMPT, M3_SKILL_LIBRARY_DEFAULT, seed_m3_evolve_blocks
from rsi.m3.schemas import DesignCandidateBatch, M3RunRequest, SignedEmpiricalProtocol
from rsi.types import CallerContext, ModuleRole

M3_STREAM = "M3_DESIGN"


class MissingPreregistrationError(RuntimeError):
    """Raised when M3 is invoked without a preregistered T2 HypothesisSet."""


class NoFeasibleDesignError(RuntimeError):
    """Raised when no candidate design passes deterministic safety & budget constraints."""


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

        objectives = self.m1_tracker.list_objectives()
        obj = next((o for o in objectives if o.objective_id == hset.parent_objective_id), None)
        if obj is None:
            if not objectives:
                raise MissingPreregistrationError("缺少关联的 M1 InquiryObjective。")
            obj = objectives[-1]
        return hset, obj

    async def run(self, req: Optional[M3RunRequest] = None) -> SignedEmpiricalProtocol:
        run_req = req or M3RunRequest()
        m3_ctx = CallerContext(role=ModuleRole.M3)

        if not self.kb.t0.is_locked():
            raise CharterNotLockedError("T0 Charter 未锁定，禁止运行 M3。")
        hset, objective = self._resolve_hset_and_objective(m3_ctx, run_req.hypothesis_set_id)

        sys_block = self.evolve_registry.get_latest(m3_ctx, "m3.proposer.system")
        skill_block = self.evolve_registry.get_latest(m3_ctx, "m3.skill_library")
        system_prompt = (sys_block.content if sys_block else M3_PROPOSER_SYSTEM_PROMPT) + "\n\n" + (
            skill_block.content if skill_block else M3_SKILL_LIBRARY_DEFAULT
        )

        hyp_brief = "\n".join(
            f"- {h.hid} ({h.role.value}, p={h.prior_weight:.2f}): {h.summary}"
            for h in hset.competing_hypotheses
        )
        user_prompt = (
            f"子问题：{objective.problem_statement}\n"
            f"收敛轨道：{objective.convergence_track.value}\n"
            f"允许实证通道：{', '.join(objective.allowed_empirical_channels)}\n"
            f"剩余预算：{run_req.budget_remaining:.2f}\n"
            f"已预注册竞争假设群 ({hset.hypothesis_set_id})：\n{hyp_brief}\n"
            f"已挂载私数 ID：{', '.join(objective.attached_dataset_ids) or '无'}\n"
            f"附加说明：{run_req.notes or '无'}"
        )

        batch = await self.llm.privileged.complete_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_cls=DesignCandidateBatch,
            call_tag="m3_proposer",
        )

        scored = self.boed.score_candidates(
            ctx=m3_ctx,
            hset=hset,
            candidates=batch.candidates,
            allowed_channels=objective.allowed_empirical_channels or ["OFFLINE_DATA_QUERY"],
            convergence_track=objective.convergence_track,
            budget_remaining=run_req.budget_remaining,
            cost_beta=run_req.cost_beta,
            lambda_prag=run_req.lambda_prag,
            prior_weights_override=run_req.prior_weights_override,
        )
        safe_candidates = [s for s in scored if s.safe]
        if not safe_candidates:
            reasons = "; ".join(f"{s.candidate.design_id}: {s.safety_reason}" for s in scored)
            raise NoFeasibleDesignError(f"所有候选实证方案均未通过安全/预算约束：{reasons}")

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
