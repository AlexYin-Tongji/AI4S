"""Four-Tier Scientific Knowledge Base CLI (L1 Formal / L2 World / L3 Hypothesis / L4 Info + Spiral Builder)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from rsi.anchor.citation_verifier import CitationVerifier
from rsi.config import RSISettings
from rsi.kb.builder import FourTierKBBuilder, SpiralBuildConfig
from rsi.kb.info.connectors import MultiSourceRouter
from rsi.kb.info.embeddings import build_embedding_provider
from rsi.kb.info.models import DeepResearchBudget
from rsi.kb.manager import KnowledgeBase
from rsi.llm.gateway import LLMGateway
from rsi.types import CallerContext, ModuleRole, SectionRole

app = typer.Typer(
    name="rsi",
    help="Scientific RSI: Cross-Disciplinary Four-Tier Knowledge Base CLI (L1–L4)",
    no_args_is_help=True,
)
kb_app = typer.Typer(help="End-to-end Four-Tier KB Spiral Build & Global Status")
info_app = typer.Typer(help="L4 Information Layer: Deep Research, Hybrid Retrieval & Topic Tree")
world_app = typer.Typer(help="L2 Causal World Model: Graph Inspect, Pearl ID & Causal BOED")
hyp_app = typer.Typer(help="L3 Hypothesis Layer: Questions, Evolved Hypotheses & Elo Debates")
formal_app = typer.Typer(help="L1 Formalization Layer: Typed Symbols, Dimensional Compiler & Validation")

app.add_typer(kb_app, name="kb")
app.add_typer(info_app, name="info")
app.add_typer(world_app, name="world")
app.add_typer(hyp_app, name="hyp")
app.add_typer(formal_app, name="formal")

console = Console()


def _ctx_m0() -> CallerContext:
    return CallerContext(role=ModuleRole.M0)


def _open_kb(settings: RSISettings, project_id: str, workspace: Optional[Path] = None) -> KnowledgeBase:
    pdir = settings.register_project(project_id, workspace) if workspace is not None else settings.project_dir(project_id)
    kb = KnowledgeBase(
        project_id=project_id,
        project_dir=pdir,
        ess_max_single=settings.ess_max_single,
        ess_max_total=settings.ess_max_total,
    )
    kb.info.configure_embedder(build_embedding_provider(settings))
    return kb


# ============================================================
# Unified Four-Tier Commands (`rsi kb ...`)
# ============================================================
@kb_app.command("build")
def kb_build(
    topic: str = typer.Argument(..., help="Cross-disciplinary scientific research topic"),
    project: str = typer.Option("default_study", "--project", "-p", help="Project ID"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="Custom project directory"),
    max_rounds: Optional[int] = typer.Option(None, "--max-rounds", help="L4 deep research max rounds"),
    local_dir: Optional[List[Path]] = typer.Option(None, "--local", "-l", help="Local PDF/MD/TXT files or folders"),
) -> None:
    """Run full Scheme-B bottom-up 4-tier spiral construction (L4 -> L2 <-> L3 -> L1)."""
    settings = RSISettings()
    kb = _open_kb(settings, project, workspace=workspace)
    llm = LLMGateway.from_settings(settings)
    router = MultiSourceRouter.from_settings(settings, local_paths=local_dir)
    verifier = CitationVerifier(online=settings.online_citation_verify, allow_grey_literature=True)
    cfg = SpiralBuildConfig(
        l4_budget=DeepResearchBudget(
            min_rounds=settings.l4_default_min_rounds,
            max_rounds=max_rounds if max_rounds is not None else settings.l4_default_max_rounds,
            max_sources_total=settings.l4_max_sources_total,
        )
    )
    builder = FourTierKBBuilder(kb=kb, llm=llm, router=router, verifier=verifier)
    report = asyncio.run(
        builder.build(
            topic=topic,
            config=cfg,
            local_paths=local_dir,
            on_progress=lambda msg: console.print(f"[cyan]•[/cyan] {msg}"),
        )
    )
    console.print(
        Panel(
            f"[bold]L4 Info[/bold]: {report.l4_report.total_sources} sources | {report.l4_report.total_chunks} chunks | {report.l4_report.total_claims} claims\n"
            f"[bold]L2 World[/bold]: {report.l2_report.variables_created} variables | {report.l2_report.edges_created} edges | Meek oriented={len(report.l2_report.meek_report.oriented_steps)}\n"
            f"[bold]L3 Hypothesis[/bold]: {len(report.l3_questions_report.questions)} questions | {len(report.l3_hypotheses_report.surviving_hypotheses)} surviving hypotheses | {len(report.l3_hypotheses_report.debate_matches)} debates\n"
            f"[bold]L1 Formal[/bold]: v{report.l1_spec.version} ({report.l1_spec.paradigm.value}) | {len(report.l1_spec.symbols)} symbols | validation_ok={report.l1_validation.ok}\n"
            f"[bold]Snapshot[/bold]: {report.snapshot.label if report.snapshot else 'none'}",
            title=f"Four-Tier KB Build Complete — {project}",
        )
    )


@kb_app.command("inspect")
def kb_inspect(project: str = typer.Argument(..., help="Project ID")) -> None:
    """Inspect overall Four-Tier Knowledge Base & Immutable Ledger integrity."""
    settings = RSISettings()
    kb = _open_kb(settings, project)
    ctx = _ctx_m0()
    verify = kb.ledger.verify_chain_integrity()
    landscape = kb.info.get_landscape(ctx)
    world_state = kb.world.get_state(ctx)
    qs = kb.hypothesis.list_questions(ctx)
    hyps = kb.hypothesis.list_hypotheses(ctx)
    spec = kb.formal.get_spec(ctx)

    console.print(
        Panel(
            f"Project: {project}\n"
            f"L1 Formal Spec: {f'v{spec.version} ({spec.paradigm.value}, {len(spec.symbols)} symbols, {spec.status.value})' if spec else 'not synthesized'}\n"
            f"L2 World Model: {len(world_state.active_variables())} variables | {len(world_state.active_edges())} edges | {len(world_state.equations)} SCM equations\n"
            f"L3 Hypotheses: {len(qs)} research questions | {len(hyps)} hypotheses | {len(kb.hypothesis.list_debates(ctx))} debates\n"
            f"L4 Info Layer: {landscape.source_count} sources | {landscape.chunk_count} chunks | {landscape.claim_count} claims\n"
            f"Ledger Chain Valid: {verify.ok} ({verify.total_events} events)",
            title="Four-Tier Knowledge Base Status",
        )
    )


# ============================================================
# L4 Information Layer Commands (`rsi info ...`)
# ============================================================
@info_app.command("research")
def info_research(
    topic: str = typer.Argument(..., help="Cross-disciplinary research topic"),
    project: str = typer.Option("default_study", "--project", "-p", help="Project ID"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="Custom project directory"),
    min_rounds: Optional[int] = typer.Option(None, "--min-rounds", help="Minimum deep research rounds"),
    max_rounds: Optional[int] = typer.Option(None, "--max-rounds", help="Maximum deep research rounds"),
    max_sources: Optional[int] = typer.Option(None, "--max-sources", help="Maximum sources to ingest"),
    local_dir: Optional[List[Path]] = typer.Option(None, "--local", "-l", help="Local PDF/MD/TXT files or folders"),
) -> None:
    """Run L4 multi-round autonomous Deep Research, chunking, distillation, and RAPTOR topic tree build."""
    settings = RSISettings()
    kb = _open_kb(settings, project, workspace=workspace)
    budget = DeepResearchBudget(
        min_rounds=min_rounds if min_rounds is not None else settings.l4_default_min_rounds,
        max_rounds=max_rounds if max_rounds is not None else settings.l4_default_max_rounds,
        max_sources_total=max_sources if max_sources is not None else settings.l4_max_sources_total,
    )
    report = asyncio.run(
        kb.info.run_deep_research_from_settings(
            ctx=_ctx_m0(),
            topic=topic,
            settings=settings,
            budget=budget,
            local_paths=local_dir,
            on_progress=lambda msg: console.print(f"[cyan]•[/cyan] {msg}"),
        )
    )
    console.print(
        Panel(
            f"[bold]Session[/bold]: {report.session_id} ({report.rounds_executed} rounds, {report.stop_reason})\n"
            f"[bold]Corpus[/bold]: {report.total_sources} sources | {report.total_chunks} chunks | {report.total_claims} claims",
            title="L4 Deep Research Complete",
        )
    )


@info_app.command("query")
def info_query(
    project: str = typer.Argument(..., help="Project ID"),
    query: str = typer.Argument(..., help="Search query"),
    mode: str = typer.Option("chunks", "--mode", "-m", help="Retrieval granularity: chunks | claims"),
    top_k: int = typer.Option(6, "--top-k", "-k", help="Number of results"),
    section: Optional[List[SectionRole]] = typer.Option(None, "--section", "-s", help="Filter by SectionRole"),
) -> None:
    """Run L4 tri-channel hybrid retrieval (BM25 + Dense + Entity/Citation PPR)."""
    settings = RSISettings()
    kb = _open_kb(settings, project)
    ctx = _ctx_m0()
    if mode == "claims":
        hits = asyncio.run(kb.info.retrieve_claims(ctx, query=query, top_k=top_k))
        table = Table(title=f"L4 Hybrid Claim Recall ({len(hits)} hits)")
        for col in ("Score", "Claim ID", "Type", "Source", "Statement"):
            table.add_column(col)
        for r in hits:
            table.add_row(
                f"{r.score:.4f}", r.claim.claim_id, r.claim.claim_type.value,
                f"{r.source.source_id} ({r.source.pub_year})",
                (r.claim.statement or f"{r.claim.subject} {r.claim.predicate} {r.claim.obj}")[:120],
            )
        console.print(table)
    else:
        hits = asyncio.run(kb.info.retrieve_chunks(ctx, query=query, top_k=top_k, section_roles=section))
        table = Table(title=f"L4 Hybrid Chunk Recall ({len(hits)} hits)")
        for col in ("Score", "Chunk ID", "Section", "Source", "Snippet"):
            table.add_column(col)
        for r in hits:
            table.add_row(
                f"{r.score:.4f}", r.chunk.chunk_id, r.chunk.section_role.value,
                f"{r.source.title[:36]} ({r.source.pub_year})", r.chunk.text.replace("\n", " ")[:120],
            )
        console.print(table)


@info_app.command("inspect")
def info_inspect(project: str = typer.Argument(..., help="Project ID")) -> None:
    """Inspect L4 topic tree landscape and latest working memory."""
    settings = RSISettings()
    kb = _open_kb(settings, project)
    ctx = _ctx_m0()
    landscape = kb.info.get_landscape(ctx)
    console.print(
        Panel(
            f"Sources: {landscape.source_count} | Chunks: {landscape.chunk_count} | Claims: {landscape.claim_count}\n"
            f"Clusters: {len(landscape.clusters)} | Contradictions: {len(landscape.contradictions)}",
            title=f"L4 Information Layer — {project}",
        )
    )
    if landscape.root:
        console.print(Panel(landscape.root.summary, title=f"[L2 Root] {landscape.root.title}"))


# ============================================================
# L2 Causal World Model Commands (`rsi world ...`)
# ============================================================
@world_app.command("inspect")
def world_inspect(project: str = typer.Argument(..., help="Project ID")) -> None:
    """Inspect L2 causal variables, PAG edges, and Causal BOED intervention rankings."""
    settings = RSISettings()
    kb = _open_kb(settings, project)
    ctx = _ctx_m0()
    state = kb.world.get_state(ctx)
    vtbl = Table(title=f"L2 World Variables ({len(state.active_variables())})")
    for col in ("Node ID", "Name", "Category", "Obs", "Unit"):
        vtbl.add_column(col)
    for v in state.active_variables():
        vtbl.add_row(v.node_id, v.name, v.category.value, v.observability.value, v.unit or "-")
    console.print(vtbl)

    etbl = Table(title=f"L2 Causal Edges ({len(state.active_edges())})")
    for col in ("Edge", "Endpoint", "Sign", "u", "Conflict", "Regime Split"):
        etbl.add_column(col)
    for e in state.active_edges():
        etbl.add_row(
            f"{e.source_id} -> {e.target_id}", e.pag_endpoint.value, e.effect_sign.value,
            f"{e.opinion_u:.2f}", f"{e.conflict_score:.2f}", str(e.recommend_regime_split),
        )
    console.print(etbl)


@world_app.command("identify")
def world_identify(
    project: str = typer.Argument(..., help="Project ID"),
    treatment: str = typer.Argument(..., help="Treatment node_id"),
    outcome: str = typer.Argument(..., help="Outcome node_id"),
) -> None:
    """Run deterministic Pearl Backdoor/Frontdoor identification & Collider check on L2."""
    settings = RSISettings()
    kb = _open_kb(settings, project)
    res = kb.world.identify_effect(_ctx_m0(), treatment_id=treatment, outcome_id=outcome)
    console.print(
        Panel(
            f"Identifiable: {res.identifiable} ({res.method})\n"
            f"Minimal Adjustment Set: {res.minimal_adjustment_set}\n"
            f"Forbidden Colliders / Descendants: {res.forbidden_colliders}\n"
            f"Mediators: {res.mediators}\n"
            f"Explanation: {res.explanation}",
            title=f"Pearl Identification: P({outcome} | do({treatment}))",
        )
    )


# ============================================================
# L3 Hypothesis Layer Commands (`rsi hyp ...`)
# ============================================================
@hyp_app.command("inspect")
def hyp_inspect(project: str = typer.Argument(..., help="Project ID")) -> None:
    """Inspect L3 mined research questions and Elo-ranked evolved hypotheses."""
    settings = RSISettings()
    kb = _open_kb(settings, project)
    ctx = _ctx_m0()
    qs = kb.hypothesis.list_questions(ctx)
    hyps = kb.hypothesis.list_hypotheses(ctx)
    qtbl = Table(title=f"L3 Research Questions ({len(qs)})")
    for col in ("ID", "Taxonomy", "Priority", "Title"):
        qtbl.add_column(col)
    for q in qs:
        qtbl.add_row(q.question_id, q.taxonomy.value, f"{q.priority_score:.2f}", q.title[:80])
    console.print(qtbl)

    htbl = Table(title=f"L3 Evolved Hypotheses ({len(hyps)})")
    for col in ("ID", "Role", "Elo", "Adjustment Set", "Status", "Title"):
        htbl.add_column(col)
    for h in hyps:
        htbl.add_row(
            h.hypothesis_id, h.role.value, f"{h.elo_rating:.0f}",
            ", ".join(h.required_adjustment_set) or "-", h.status.value, h.title[:70],
        )
    console.print(htbl)


# ============================================================
# L1 Formalization Layer Commands (`rsi formal ...`)
# ============================================================
@formal_app.command("inspect")
def formal_inspect(project: str = typer.Argument(..., help="Project ID")) -> None:
    """Display compiled L1 FormalProblemSpec prompt block and validation report."""
    settings = RSISettings()
    kb = _open_kb(settings, project)
    ctx = _ctx_m0()
    spec = kb.formal.get_spec(ctx)
    if spec is None:
        console.print("[yellow]No L1 FormalProblemSpec found for this project.[/yellow]")
        return
    val = kb.formal.validate_all(spec, world_state=kb.world.get_state(ctx), hypotheses=kb.hypothesis.list_hypotheses(ctx))
    console.print(Panel(spec.compiled_prompt_block, title=f"L1 FormalProblemSpec v{spec.version} ({spec.spec_hash[:12]})"))
    console.print(
        Panel(
            f"Validation OK: {val.ok} | Errors: {len(val.errors)} | Warnings: {len(val.warnings)}",
            title="L1 Cross-Layer Compiler Check",
        )
    )


if __name__ == "__main__":
    app()
