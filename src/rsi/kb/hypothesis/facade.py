"""L3 Persistent Store & Unified Facade (synced with T2 Hypothesis Ledger & SHA-256 preregistration)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import List, Optional, Sequence

from rsi.anchor.camel_guard import AnchorViolationError, CaMeLGuard
from rsi.anchor.ledger import ImmutableEventLedger, canonical_hash
from rsi.kb.hypothesis.evolution_engine import HypothesisEvolutionEngine
from rsi.kb.hypothesis.models import (
    DebateMatchResult,
    EvolvedHypothesis,
    HypothesisEvolutionReport,
    QuestionMiningReport,
    QuestionTaxonomy,
    ResearchQuestion,
)
from rsi.kb.hypothesis.question_miner import ScientificQuestionMiner
from rsi.kb.info.facade import InformationLayerFacade
from rsi.kb.models import HypothesisCard, ResearchIssue
from rsi.kb.t2_ledger import T2HypothesisLedger
from rsi.kb.world.facade import WorldModelFacade
from rsi.llm.gateway import LLMGateway
from rsi.types import ActionKind, CallerContext, HypothesisStatus, IssueKind, IssueStatus, ResourceKind


def _taxonomy_to_legacy_issue_kind(tax: QuestionTaxonomy) -> IssueKind:
    if tax == QuestionTaxonomy.CONTRADICTION:
        return IssueKind.CONFLICT
    if tax == QuestionTaxonomy.BOUNDARY_ASSUMPTION_FAILURE:
        return IssueKind.ANOMALY
    return IssueKind.BLIND_SPOT


class HypothesisLayerStore:
    """SQLite persistence for L3 ResearchQuestions, EvolvedHypotheses, and DebateMatches."""

    def __init__(self, db_path: Path, ledger: ImmutableEventLedger, t2_ledger: T2HypothesisLedger) -> None:
        self.db_path = db_path
        self.ledger = ledger
        self.t2 = t2_ledger
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS l3_questions (
                    question_id TEXT PRIMARY KEY,
                    taxonomy TEXT NOT NULL,
                    status TEXT NOT NULL,
                    priority_score REAL NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS l3_hypotheses (
                    hypothesis_id TEXT PRIMARY KEY,
                    question_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    elo_rating REAL NOT NULL,
                    preregistration_hash TEXT,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS l3_debates (
                    match_id TEXT PRIMARY KEY,
                    question_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )

    def _assert_write(self, ctx: CallerContext) -> None:
        try:
            CaMeLGuard.assert_allowed(ctx, ResourceKind.T2_LEDGER, ActionKind.WRITE_APPEND)
        except Exception:
            CaMeLGuard.assert_allowed(ctx, ResourceKind.T2_LEDGER, ActionKind.WRITE_DRAFT)

    def upsert_question(self, ctx: CallerContext, q: ResearchQuestion, sync_t2: bool = True) -> ResearchQuestion:
        self._assert_write(ctx)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO l3_questions (
                    question_id, taxonomy, status, priority_score, payload_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (q.question_id, q.taxonomy.value, q.status.value, q.priority_score, q.model_dump_json()),
            )
        if sync_t2:
            self.t2.upsert_issue(
                ctx,
                ResearchIssue(
                    issue_id=q.question_id,
                    kind=_taxonomy_to_legacy_issue_kind(q.taxonomy),
                    title=q.title,
                    summary=q.question_statement,
                    target_node_ids=q.target_node_ids,
                    target_edge_ids=q.target_edge_ids,
                    claim_refs=q.claim_refs,
                    suspected_moderators=q.suspected_moderators,
                    status=q.status,
                ),
            )
        self.ledger.append("L3", ctx.role.value, "UPSERT_L3_QUESTION", q.model_dump(mode="json"))
        return q

    def upsert_hypothesis_draft(self, ctx: CallerContext, hyp: EvolvedHypothesis) -> EvolvedHypothesis:
        self._assert_write(ctx)
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT preregistration_hash FROM l3_hypotheses WHERE hypothesis_id = ?", (hyp.hypothesis_id,)
            ).fetchone()
            if existing is not None and existing["preregistration_hash"]:
                raise AnchorViolationError(
                    f"L3 Hypothesis '{hyp.hypothesis_id}' is already preregistered and immutable; "
                    "create a child hypothesis with parent_id instead."
                )
            conn.execute(
                """
                INSERT OR REPLACE INTO l3_hypotheses (
                    hypothesis_id, question_id, status, elo_rating, preregistration_hash, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    hyp.hypothesis_id,
                    hyp.question_id,
                    hyp.status.value,
                    hyp.elo_rating,
                    hyp.preregistration_hash,
                    hyp.model_dump_json(),
                ),
            )
        self.ledger.append("L3", ctx.role.value, "UPSERT_L3_HYPOTHESIS_DRAFT", hyp.model_dump(mode="json"))
        return hyp

    def preregister_hypothesis(self, ctx: CallerContext, hyp: EvolvedHypothesis) -> EvolvedHypothesis:
        """Validate invariants and lock immutable SHA-256 preregistration hash in L3 + T2."""
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T2_LEDGER, ActionKind.WRITE_APPEND)
        CaMeLGuard.assert_v3_hypothesis_card_invariants(
            mechanism_statement=hyp.mechanism_statement,
            baseline_ref=hyp.baseline_ref,
            falsifiable_criteria=hyp.falsifiable_criteria,
            proposed_pag_patch=hyp.proposed_world_patch.model_dump(mode="json"),
        )
        lock_material = {
            "hypothesis_id": hyp.hypothesis_id,
            "question_id": hyp.question_id,
            "role": hyp.role.value,
            "title": hyp.title,
            "mechanism_statement": hyp.mechanism_statement,
            "baseline_ref": hyp.baseline_ref,
            "formal_prediction": hyp.formal_prediction,
            "falsifiable_criteria": hyp.falsifiable_criteria,
            "proposed_world_patch": hyp.proposed_world_patch.model_dump(mode="json"),
            "required_adjustment_set": hyp.required_adjustment_set,
            "grounded_in": hyp.grounded_in.model_dump(mode="json"),
        }
        prereg_hash = canonical_hash(lock_material)
        locked = hyp.model_copy(
            update={"preregistration_hash": prereg_hash, "status": HypothesisStatus.PREREGISTERED}
        )
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT preregistration_hash FROM l3_hypotheses WHERE hypothesis_id = ?", (locked.hypothesis_id,)
            ).fetchone()
            if existing is not None and existing["preregistration_hash"]:
                raise AnchorViolationError(f"Hypothesis '{locked.hypothesis_id}' already preregistered.")
            conn.execute(
                """
                INSERT OR REPLACE INTO l3_hypotheses (
                    hypothesis_id, question_id, status, elo_rating, preregistration_hash, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    locked.hypothesis_id,
                    locked.question_id,
                    locked.status.value,
                    locked.elo_rating,
                    prereg_hash,
                    locked.model_dump_json(),
                ),
            )
        # Mirror into T2 HypothesisCard ledger for full backward compatibility
        self.t2.preregister_hypothesis_card(
            ctx,
            HypothesisCard(
                hypothesis_id=locked.hypothesis_id,
                parent_id=locked.parent_id,
                competing_group_id=locked.competing_group_id,
                target_issue_id=locked.question_id,
                title=locked.title,
                mechanism_statement=locked.mechanism_statement,
                baseline_ref=locked.baseline_ref,
                falsifiable_criteria=locked.falsifiable_criteria,
                proposed_pag_patch=locked.proposed_world_patch,
                grounded_in=locked.grounded_in,
            ),
        )
        self.ledger.append("L3", ctx.role.value, "PREREGISTER_L3_HYPOTHESIS", locked.model_dump(mode="json"))
        return locked

    def record_debate(self, ctx: CallerContext, match: DebateMatchResult) -> DebateMatchResult:
        self._assert_write(ctx)
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO l3_debates (match_id, question_id, payload_json) VALUES (?, ?, ?)",
                (match.match_id, match.question_id, match.model_dump_json()),
            )
        self.ledger.append("L3", ctx.role.value, "RECORD_L3_DEBATE", match.model_dump(mode="json"))
        return match

    def list_questions(self, ctx: CallerContext, status: Optional[IssueStatus] = None) -> List[ResearchQuestion]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T2_LEDGER, ActionKind.READ)
        with self._connect() as conn:
            if status is not None:
                rows = conn.execute(
                    "SELECT payload_json FROM l3_questions WHERE status = ? ORDER BY priority_score DESC",
                    (status.value,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT payload_json FROM l3_questions ORDER BY priority_score DESC").fetchall()
        return [ResearchQuestion.model_validate_json(r["payload_json"]) for r in rows]

    def list_hypotheses(
        self, ctx: CallerContext, question_id: Optional[str] = None
    ) -> List[EvolvedHypothesis]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T2_LEDGER, ActionKind.READ)
        with self._connect() as conn:
            if question_id is not None:
                rows = conn.execute(
                    "SELECT payload_json FROM l3_hypotheses WHERE question_id = ? ORDER BY elo_rating DESC",
                    (question_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT payload_json FROM l3_hypotheses ORDER BY elo_rating DESC").fetchall()
        return [EvolvedHypothesis.model_validate_json(r["payload_json"]) for r in rows]

    def list_debates(self, ctx: CallerContext, question_id: Optional[str] = None) -> List[DebateMatchResult]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T2_LEDGER, ActionKind.READ)
        with self._connect() as conn:
            if question_id is not None:
                rows = conn.execute(
                    "SELECT payload_json FROM l3_debates WHERE question_id = ? ORDER BY rowid ASC",
                    (question_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT payload_json FROM l3_debates ORDER BY rowid ASC").fetchall()
        return [DebateMatchResult.model_validate_json(r["payload_json"]) for r in rows]


class HypothesisLayerFacade:
    """Unified L3 facade for Question Discovery, Co-Scientist Hypothesis Evolution & Preregistration."""

    def __init__(self, db_path: Path, ledger: ImmutableEventLedger, t2_ledger: T2HypothesisLedger) -> None:
        self.store = HypothesisLayerStore(db_path=db_path, ledger=ledger, t2_ledger=t2_ledger)

    async def mine_questions(
        self,
        ctx: CallerContext,
        research_topic: str,
        info: InformationLayerFacade,
        world: WorldModelFacade,
        llm: LLMGateway,
        max_questions: int = 6,
    ) -> QuestionMiningReport:
        miner = ScientificQuestionMiner(llm=llm)
        report = await miner.mine_questions(
            ctx=ctx, research_topic=research_topic, info=info, world=world, max_questions=max_questions
        )
        for q in report.questions:
            self.store.upsert_question(ctx, q, sync_t2=True)
        return report

    async def generate_and_evolve(
        self,
        ctx: CallerContext,
        info: InformationLayerFacade,
        world: WorldModelFacade,
        llm: LLMGateway,
        questions: Optional[Sequence[ResearchQuestion]] = None,
        max_questions_to_expand: int = 3,
        proximity_dedup_threshold: float = 0.86,
    ) -> HypothesisEvolutionReport:
        target_qs = list(questions) if questions is not None else self.store.list_questions(ctx)
        engine = HypothesisEvolutionEngine(
            llm=llm, proximity_dedup_threshold=proximity_dedup_threshold
        )
        report = await engine.generate_and_evolve(
            ctx=ctx,
            questions=target_qs,
            info=info,
            world=world,
            max_questions_to_expand=max_questions_to_expand,
        )
        for hyp in report.surviving_hypotheses:
            self.store.upsert_hypothesis_draft(ctx, hyp)
        for m in report.debate_matches:
            self.store.record_debate(ctx, m)
        return report

    def preregister(self, ctx: CallerContext, hypothesis_id: str) -> EvolvedHypothesis:
        hyps = {h.hypothesis_id: h for h in self.store.list_hypotheses(ctx)}
        if hypothesis_id not in hyps:
            raise KeyError(f"Unknown L3 hypothesis_id: {hypothesis_id}")
        return self.store.preregister_hypothesis(ctx, hyps[hypothesis_id])

    def list_questions(self, ctx: CallerContext, status: Optional[IssueStatus] = None) -> List[ResearchQuestion]:
        return self.store.list_questions(ctx, status=status)

    def list_hypotheses(self, ctx: CallerContext, question_id: Optional[str] = None) -> List[EvolvedHypothesis]:
        return self.store.list_hypotheses(ctx, question_id=question_id)

    def list_debates(self, ctx: CallerContext, question_id: Optional[str] = None) -> List[DebateMatchResult]:
        return self.store.list_debates(ctx, question_id=question_id)
