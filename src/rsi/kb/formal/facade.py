"""L1 Persistent Store, Bottom-Up Synthesizer & Unified FormalLayerFacade (synced with T0 HardCore)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rsi.anchor.camel_guard import AnchorViolationError, CaMeLGuard
from rsi.anchor.ledger import ImmutableEventLedger, canonical_hash
from rsi.kb.formal.compiler import compile_formal_prompt_block, export_machine_contract
from rsi.kb.formal.dimensions import parse_unit_to_dimension
from rsi.kb.formal.models import (
    DomainSpace,
    FormalConstraint,
    FormalProblemSpec,
    FormalSpecDraftOutput,
    FormalValidationReport,
    FormalizationRevisionAlert,
    GuardrailSpec,
    OperationalContract,
    ProblemParadigmType,
    TypedSymbol,
)
from rsi.kb.formal.validator import (
    check_assumption_pressure,
    validate_formal_spec,
    validate_hypothesis,
    validate_world_graph,
)
from rsi.kb.hypothesis.models import EvolvedHypothesis, ResearchQuestion
from rsi.kb.info.facade import InformationLayerFacade
from rsi.kb.models import (
    CanonicalTerm,
    EvalAnchor,
    HardCoreAxiom,
    OperationalDefinition,
    ResearchScope,
)
from rsi.kb.t0_hardcore import T0HardCoreStore
from rsi.kb.world.models import WorldGraphState
from rsi.llm.gateway import LLMGateway
from rsi.types import ActionKind, CallerContext, HardCoreStatus, PremiseType, ResourceKind

_SYNTHESIZE_L1_SYSTEM = """你是跨学科科研知识库 L1（符号定义与问题形式化层）的编译器设计师。
请基于自底向上涌现的 L4 文献景观、L2 因果世界模型变量与 L3 核心科学问题/竞争假设，提炼出一份严谨、可机检的形式化问题规范（FormalSpecDraftOutput）：
1. **Typed Symbol Registry（symbols）**：将 L2 的核心变量注册为带类型（value_type）、标准单位（unit，如 nm / s / ms / GB/s / ratio / pH / USD / 1）、合法值域（domain_min/max）与跨论文 aliases 的规范符号，并填写 linked_world_node_id 绑定 L2 节点；code_identifier 必须为合法 Python 标识符（如 `fv_fm_ratio`）；
2. **Operational Contracts**：为关键构念定义可测计算公式与测量协议；公式中用到的变量名必须严格来自 symbols 的 code_identifier 且保持量纲一致；
3. **Problem Tuple P = (D, X, Y, C, O)**：明确适用域 domain_space、可控干预符号 intervention_symbol_ids、主指标 primary_metric_symbol_id、护栏 guardrails 与公平基线 baseline_definition；
4. **Hard Invariants vs Working Assumptions（constraints）**：区分不可违背的硬性不变式（is_hard_invariant=true，如守恒律、物理上下界、公平对比约束）与可被后续证据推翻的工作假设（is_hard_invariant=false）。"""


class FormalLayerStore:
    """Versioned SQLite persistence for L1 FormalProblemSpecs, synced with T0HardCoreStore."""

    def __init__(self, db_path: Path, ledger: ImmutableEventLedger, t0_store: T0HardCoreStore) -> None:
        self.db_path = db_path
        self.ledger = ledger
        self.t0 = t0_store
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
                CREATE TABLE IF NOT EXISTS l1_formal_specs (
                    version INTEGER PRIMARY KEY,
                    spec_id TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL,
                    spec_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )

    def _enrich_and_compile(self, spec: FormalProblemSpec) -> FormalProblemSpec:
        enriched_syms: List[TypedSymbol] = []
        for s in spec.symbols:
            dim = s.dimension if s.dimension is not None else parse_unit_to_dimension(s.unit)
            enriched_syms.append(s.model_copy(update={"dimension": dim}))
        prelim = spec.model_copy(update={"symbols": enriched_syms})
        prompt_block = compile_formal_prompt_block(prelim)
        hash_body = prelim.model_dump(mode="json", exclude={"spec_hash", "compiled_prompt_block", "created_at"})
        return prelim.model_copy(
            update={
                "compiled_prompt_block": prompt_block,
                "spec_hash": canonical_hash(hash_body),
            }
        )

    def save_draft(self, ctx: CallerContext, spec: FormalProblemSpec, sync_t0: bool = True) -> FormalProblemSpec:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T0_HARDCORE, ActionKind.WRITE_DRAFT)
        compiled = self._enrich_and_compile(spec.model_copy(update={"status": HardCoreStatus.DRAFT_PENDING_HUMAN}))
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT status FROM l1_formal_specs WHERE version = ?", (compiled.version,)
            ).fetchone()
            if existing is not None and existing["status"] == HardCoreStatus.LOCKED.value:
                raise AnchorViolationError(
                    f"L1 FormalProblemSpec v{compiled.version} is LOCKED; call revise_spec() with ANCHOR role to issue v{compiled.version + 1}."
                )
            conn.execute(
                """
                INSERT OR REPLACE INTO l1_formal_specs (version, spec_id, status, spec_hash, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (compiled.version, compiled.spec_id, compiled.status.value, compiled.spec_hash, compiled.model_dump_json()),
            )
        if sync_t0 and not self.t0.is_locked():
            self._mirror_to_t0_drafts(ctx, compiled)
        self.ledger.append("L1", ctx.role.value, "SAVE_L1_SPEC_DRAFT", compiled.model_dump(mode="json"))
        return compiled

    def _mirror_to_t0_drafts(self, ctx: CallerContext, spec: FormalProblemSpec) -> None:
        self.t0.set_scope(
            ctx,
            ResearchScope(
                population=spec.domain_space.system_or_population,
                scenario=spec.domain_space.scenario,
                time_window=spec.domain_space.time_window,
                region=spec.domain_space.region_or_environment,
                exclusions=spec.domain_space.exclusions,
                status=HardCoreStatus.DRAFT_PENDING_HUMAN,
            ),
        )
        for sym in spec.symbols:
            self.t0.upsert_glossary_term(
                ctx,
                CanonicalTerm(
                    term_id=sym.symbol_id,
                    canonical_name=sym.canonical_name,
                    symbol=sym.latex_symbol or sym.code_identifier,
                    definition=f"{sym.definition} (unit={sym.unit}, type={sym.value_type.value})".strip(),
                    aliases=sym.aliases,
                ),
            )
        for cst in spec.constraints:
            self.t0.upsert_axiom(
                ctx,
                HardCoreAxiom(
                    axiom_id=cst.constraint_id,
                    name=cst.name,
                    expression=cst.expression,
                    description=cst.description,
                    premise_type=PremiseType.THEORY_BOUND if cst.is_hard_invariant else PremiseType.DOMAIN_CONSENSUS,
                    status=HardCoreStatus.DRAFT_PENDING_HUMAN,
                    version=spec.version,
                ),
            )
        sym_lookup = {s.symbol_id: s.code_identifier for s in spec.symbols}
        for opc in spec.operational_contracts:
            self.t0.upsert_definition(
                ctx,
                OperationalDefinition(
                    def_id=opc.contract_id,
                    target_construct=opc.construct_name,
                    metric_name=sym_lookup.get(opc.target_symbol_id, opc.target_symbol_id),
                    mathematical_formula=opc.formula_expr or opc.measurement_protocol,
                    empirical_channel=opc.empirical_channel,
                    status=HardCoreStatus.DRAFT_PENDING_HUMAN,
                ),
            )
        self.t0.set_eval_anchor(
            ctx,
            EvalAnchor(
                primary_metric=sym_lookup.get(spec.primary_metric_symbol_id, spec.primary_metric_symbol_id),
                guardrail_metrics=[
                    f"{sym_lookup.get(g.symbol_id, g.symbol_id)}: {g.requirement}" for g in spec.guardrails
                ],
                baseline_definition=spec.baseline_definition,
            ),
        )

    def lock_spec(self, ctx: CallerContext, version: Optional[int] = None) -> FormalProblemSpec:
        """Freeze an L1 FormalProblemSpec version (ANCHOR + human approval token)."""
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T0_HARDCORE, ActionKind.LOCK)
        if not ctx.hag_approval_token:
            raise AnchorViolationError("Locking L1 FormalProblemSpec requires hag_approval_token.")
        current = self.get_spec(ctx, version=version)
        if current is None:
            raise KeyError("No L1 FormalProblemSpec found to lock.")
        locked = self._enrich_and_compile(
            current.model_copy(
                update={
                    "status": HardCoreStatus.LOCKED,
                    "constraints": [c.model_copy(update={"status": HardCoreStatus.LOCKED}) for c in current.constraints],
                }
            )
        )
        with self._connect() as conn:
            conn.execute(
                "UPDATE l1_formal_specs SET status = ?, spec_hash = ?, payload_json = ? WHERE version = ?",
                (locked.status.value, locked.spec_hash, locked.model_dump_json(), locked.version),
            )
        self.ledger.append("L1", ctx.role.value, "LOCK_L1_SPEC", locked.model_dump(mode="json"))
        return locked

    def revise_spec(
        self,
        ctx: CallerContext,
        revision_reason: str,
        domain_space: Optional[DomainSpace] = None,
        symbols: Optional[List[TypedSymbol]] = None,
        operational_contracts: Optional[List[OperationalContract]] = None,
        constraints: Optional[List[FormalConstraint]] = None,
        guardrails: Optional[List[GuardrailSpec]] = None,
    ) -> FormalProblemSpec:
        """Issue immutable version v(k+1) superseding current locked spec (ANCHOR + human token)."""
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T0_HARDCORE, ActionKind.REVISE_CHARTER)
        if not ctx.hag_approval_token:
            raise AnchorViolationError("Revising locked L1 FormalProblemSpec requires hag_approval_token.")
        current = self.get_spec(ctx)
        if current is None:
            raise KeyError("Cannot revise L1 spec before v1 exists.")
        next_v = current.version + 1
        revised = self._enrich_and_compile(
            FormalProblemSpec(
                project_id=current.project_id,
                version=next_v,
                supersedes_spec_id=current.spec_id,
                revision_reason=revision_reason,
                query_raw=current.query_raw,
                paradigm=current.paradigm,
                domain_space=domain_space or current.domain_space,
                symbols=symbols if symbols is not None else current.symbols,
                operational_contracts=(
                    operational_contracts if operational_contracts is not None else current.operational_contracts
                ),
                intervention_symbol_ids=current.intervention_symbol_ids,
                primary_metric_symbol_id=current.primary_metric_symbol_id,
                objective_direction=current.objective_direction,
                guardrails=guardrails if guardrails is not None else current.guardrails,
                baseline_definition=current.baseline_definition,
                constraints=[
                    c.model_copy(update={"status": HardCoreStatus.LOCKED})
                    for c in (constraints if constraints is not None else current.constraints)
                ],
                status=HardCoreStatus.LOCKED,
            )
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO l1_formal_specs (version, spec_id, status, spec_hash, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (revised.version, revised.spec_id, revised.status.value, revised.spec_hash, revised.model_dump_json()),
            )
        self.ledger.append("L1", ctx.role.value, "REVISE_L1_SPEC", revised.model_dump(mode="json"))
        return revised

    def get_spec(self, ctx: CallerContext, version: Optional[int] = None) -> Optional[FormalProblemSpec]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T0_HARDCORE, ActionKind.READ)
        with self._connect() as conn:
            if version is not None:
                row = conn.execute(
                    "SELECT payload_json FROM l1_formal_specs WHERE version = ?", (version,)
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT payload_json FROM l1_formal_specs ORDER BY version DESC LIMIT 1"
                ).fetchone()
        return FormalProblemSpec.model_validate_json(row["payload_json"]) if row else None

    def list_versions(self, ctx: CallerContext) -> List[FormalProblemSpec]:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.T0_HARDCORE, ActionKind.READ)
        with self._connect() as conn:
            rows = conn.execute("SELECT payload_json FROM l1_formal_specs ORDER BY version ASC").fetchall()
        return [FormalProblemSpec.model_validate_json(r["payload_json"]) for r in rows]


class FormalLayerFacade:
    """Unified L1 Symbol Registry, Dimensional Compiler & Cross-Layer Validator facade."""

    def __init__(
        self,
        project_id: str,
        db_path: Path,
        ledger: ImmutableEventLedger,
        t0_store: T0HardCoreStore,
    ) -> None:
        self.project_id = project_id
        self.store = FormalLayerStore(db_path=db_path, ledger=ledger, t0_store=t0_store)

    async def synthesize_from_kb(
        self,
        ctx: CallerContext,
        query_raw: str,
        info: InformationLayerFacade,
        world_state: WorldGraphState,
        questions: Sequence[ResearchQuestion],
        hypotheses: Sequence[EvolvedHypothesis],
        llm: LLMGateway,
    ) -> Tuple[FormalProblemSpec, FormalValidationReport]:
        """Bottom-up L1 synthesis distilling TypedSymbols & P=(D,X,Y,C,O) from L4 + L2 + L3."""
        landscape = info.get_landscape(ctx)
        nodes_txt = "\n".join(
            f"- node_id={v.node_id} | name={v.name} | sym={v.symbol} | cat={v.category.value} | "
            f"unit={v.unit or '1'} | range={v.value_range} | aliases={v.aliases[:4]}"
            for v in world_state.active_variables()
        ) or "（无 L2 节点）"
        qs_txt = "\n".join(
            f"- [{q.question_id}] ({q.taxonomy.value}) {q.title}: {q.question_statement}"
            for q in questions[:6]
        ) or "（无 L3 问题）"
        hyps_txt = "\n".join(
            f"- [{h.hypothesis_id}] ({h.role.value}, Elo={h.elo_rating:.0f}) {h.title}: {h.mechanism_statement} | 证伪={h.falsifiable_criteria}"
            for h in hypotheses[:6]
        ) or "（无 L3 假设）"

        draft = await llm.privileged.complete_structured(
            system_prompt=_SYNTHESIZE_L1_SYSTEM,
            user_prompt=(
                f"原始研究课题：{query_raw}\n\n"
                f"### L4 文献景观综述\n{landscape.root.summary if landscape.root else '（无）'}\n\n"
                f"### L2 因果世界模型变量清单\n{nodes_txt}\n\n"
                f"### L3 核心科学问题\n{qs_txt}\n\n"
                f"### L3 高分竞争假设\n{hyps_txt}\n\n"
                "请提炼出类型化、量纲一致、可机检的 FormalSpecDraftOutput。"
            ),
            schema_cls=FormalSpecDraftOutput,
            call_tag="l1_synthesize_formal_spec",
        )
        spec = FormalProblemSpec(
            project_id=self.project_id,
            version=1,
            query_raw=query_raw,
            paradigm=draft.paradigm,
            domain_space=draft.domain_space,
            symbols=draft.symbols,
            operational_contracts=draft.operational_contracts,
            intervention_symbol_ids=draft.intervention_symbol_ids,
            primary_metric_symbol_id=draft.primary_metric_symbol_id,
            objective_direction=draft.objective_direction,
            guardrails=draft.guardrails,
            baseline_definition=draft.baseline_definition,
            constraints=draft.constraints,
        )
        saved = self.store.save_draft(ctx, spec, sync_t0=True)
        report = self.validate_all(saved, world_state=world_state, hypotheses=hypotheses)
        return saved, report

    def save_draft(self, ctx: CallerContext, spec: FormalProblemSpec) -> FormalProblemSpec:
        return self.store.save_draft(ctx, spec, sync_t0=True)

    def lock_spec(self, ctx: CallerContext, version: Optional[int] = None) -> FormalProblemSpec:
        return self.store.lock_spec(ctx, version=version)

    def revise_spec(
        self,
        ctx: CallerContext,
        revision_reason: str,
        **kwargs: Any,
    ) -> FormalProblemSpec:
        return self.store.revise_spec(ctx, revision_reason=revision_reason, **kwargs)

    def get_spec(self, ctx: CallerContext, version: Optional[int] = None) -> Optional[FormalProblemSpec]:
        return self.store.get_spec(ctx, version=version)

    def list_versions(self, ctx: CallerContext) -> List[FormalProblemSpec]:
        return self.store.list_versions(ctx)

    def export_contract(self, ctx: CallerContext, version: Optional[int] = None) -> Optional[Dict[str, Any]]:
        spec = self.get_spec(ctx, version=version)
        return export_machine_contract(spec) if spec else None

    def validate_all(
        self,
        spec: FormalProblemSpec,
        world_state: Optional[WorldGraphState] = None,
        hypotheses: Optional[Sequence[EvolvedHypothesis]] = None,
    ) -> FormalValidationReport:
        """Run full compiler checks across L1 spec, L2 world graph, and L3 hypotheses."""
        rep = validate_formal_spec(spec)
        errors = list(rep.errors)
        warnings = list(rep.warnings)
        if world_state is not None:
            w_rep = validate_world_graph(spec, world_state)
            errors.extend(w_rep.errors)
            warnings.extend(w_rep.warnings)
        for h in hypotheses or ():
            h_rep = validate_hypothesis(spec, h)
            errors.extend(h_rep.errors)
            warnings.extend(h_rep.warnings)
        return FormalValidationReport(ok=(len(errors) == 0), errors=errors, warnings=warnings)

    def check_assumption_pressure(
        self,
        ctx: CallerContext,
        world_state: WorldGraphState,
        questions: Sequence[ResearchQuestion],
    ) -> List[FormalizationRevisionAlert]:
        spec = self.get_spec(ctx)
        if spec is None:
            return []
        return check_assumption_pressure(spec, world_state, questions)
