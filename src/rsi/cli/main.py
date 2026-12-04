"""Four-Tier Scientific Knowledge Base CLI (L1 Formal / L2 World / L3 Hypothesis / L4 Info + Spiral Builder)."""

from __future__ import annotations

import asyncio
import signal
from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from rsi.anchor.citation_verifier import CitationVerifier
from rsi.config import RSISettings
from rsi.kb.builder import FourTierKBBuilder, SpiralBuildConfig
from rsi.kb.info.chunker import DocumentFetcher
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
    local_dir: Optional[List[Path]] = typer.Option(None, "--local", "-l", help="Local literature & dataset files or folders"),
    local_only: bool = typer.Option(False, "--local-only", help="Build strictly from --local files/folders without web search"),
) -> None:
    """Run full Scheme-B bottom-up 4-tier spiral construction (L4 -> L2 <-> L3 -> L1)."""
    settings = RSISettings()
    kb = _open_kb(settings, project, workspace=workspace)
    llm = LLMGateway.from_settings(settings)
    router = MultiSourceRouter.from_settings(settings)
    verifier = CitationVerifier(online=settings.online_citation_verify, allow_grey_literature=True)
    fetcher = DocumentFetcher.from_settings(settings, online=verifier.online)
    cfg = SpiralBuildConfig(
        l4_budget=DeepResearchBudget(
            min_rounds=settings.l4_default_min_rounds,
            max_rounds=max_rounds if max_rounds is not None else settings.l4_default_max_rounds,
            max_sources_total=settings.l4_max_sources_total,
        ),
        local_only=local_only,
    )
    builder = FourTierKBBuilder(kb=kb, llm=llm, router=router, verifier=verifier, fetcher=fetcher)
    report = asyncio.run(
        builder.build(
            topic=topic,
            config=cfg,
            local_paths=local_dir,
            on_progress=lambda msg: console.print(f"[cyan]•[/cyan] {msg}"),
        )
    )
    vault_count = len(kb.vault.list_entries(_ctx_m0()))
    console.print(
        Panel(
            f"[bold]L4 Info[/bold]: {report.l4_report.total_sources} sources | {report.l4_report.total_chunks} chunks | {report.l4_report.total_claims} claims | {vault_count} vault datasets\n"
            f"[bold]L2 World[/bold]: {report.l2_report.variables_created} variables | {report.l2_report.edges_created} edges | Meek oriented={len(report.l2_report.meek_report.oriented_steps)}\n"
            f"[bold]L3 Hypothesis[/bold]: {len(report.l3_questions_report.questions)} questions | {len(report.l3_hypotheses_report.surviving_hypotheses)} surviving hypotheses | {len(report.l3_hypotheses_report.debate_matches)} debates\n"
            f"[bold]L1 Formal[/bold]: v{report.l1_spec.version} ({report.l1_spec.paradigm.value}) | {len(report.l1_spec.symbols)} symbols | validation_ok={report.l1_validation.ok}\n"
            f"[bold]Snapshot[/bold]: {report.snapshot.label if report.snapshot else 'none'}",
            title=f"Four-Tier KB Build Complete — {project}",
        )
    )


@kb_app.command("ingest")
def kb_ingest(
    paths: List[Path] = typer.Argument(..., help="Local files or directories containing literature & datasets"),
    project: str = typer.Option("default_study", "--project", "-p", help="Project ID"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="Custom project directory"),
    topic: str = typer.Option("", "--topic", "-t", help="Optional research topic context for LLM distillation"),
    no_topic_tree: bool = typer.Option(False, "--no-topic-tree", help="Skip rebuilding the L4 topic tree"),
) -> None:
    """Directly ingest ALL user-curated literature & datasets from local folder(s) into SQLite + DataVault."""
    settings = RSISettings()
    kb = _open_kb(settings, project, workspace=workspace)
    report = asyncio.run(
        kb.info.ingest_local_directory_from_settings(
            ctx=_ctx_m0(),
            paths=paths,
            settings=settings,
            topic=topic,
            vault=kb.vault,
            rebuild_topic_tree=not no_topic_tree,
            on_progress=lambda msg: console.print(f"[cyan]•[/cyan] {msg}"),
        )
    )
    console.print(
        Panel(
            f"[bold]Documents[/bold]: {report.ingested_documents}/{report.scanned_documents} ingested\n"
            f"[bold]Datasets[/bold]: {report.ingested_datasets}/{report.scanned_datasets} mounted & indexed\n"
            f"[bold]Stored[/bold]: {report.total_chunks_stored} chunks | {report.total_claims_extracted} claims\n"
            f"[bold]Skipped (already in KB)[/bold]: {len(report.skipped_existing)} | [bold]Unsupported[/bold]: {len(report.unsupported_files)} | [bold]Failed[/bold]: {len(report.failed_files)}",
            title=f"Local Directory Ingestion Complete — {project}",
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
    vault_entries = kb.vault.list_entries(ctx)

    console.print(
        Panel(
            f"Project: {project}\n"
            f"L1 Formal Spec: {f'v{spec.version} ({spec.paradigm.value}, {len(spec.symbols)} symbols, {spec.status.value})' if spec else 'not synthesized'}\n"
            f"L2 World Model: {len(world_state.active_variables())} variables | {len(world_state.active_edges())} edges | {len(world_state.equations)} SCM equations\n"
            f"L3 Hypotheses: {len(qs)} research questions | {len(hyps)} hypotheses | {len(kb.hypothesis.list_debates(ctx))} debates\n"
            f"L4 Info Layer: {landscape.source_count} sources | {landscape.chunk_count} chunks | {landscape.claim_count} claims | {len(vault_entries)} vault datasets\n"
            f"Ledger Chain Valid: {verify.ok} ({verify.total_events} events)",
            title="Four-Tier Knowledge Base Status",
        )
    )


# ============================================================
# L4 Information Layer Commands (`rsi info ...`)
# ============================================================
@info_app.command("ingest")
def info_ingest(
    paths: List[Path] = typer.Argument(..., help="Local files or directories containing literature & datasets"),
    project: str = typer.Option("default_study", "--project", "-p", help="Project ID"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="Custom project directory"),
    topic: str = typer.Option("", "--topic", "-t", help="Optional research topic context"),
    no_topic_tree: bool = typer.Option(False, "--no-topic-tree", help="Skip rebuilding the L4 topic tree"),
) -> None:
    """Directly ingest a local directory of literature and datasets into L4 + ReadOnlyDataVault."""
    kb_ingest(paths=paths, project=project, workspace=workspace, topic=topic, no_topic_tree=no_topic_tree)


@info_app.command("research")
def info_research(
    topic: str = typer.Argument(..., help="Cross-disciplinary research topic"),
    project: str = typer.Option("default_study", "--project", "-p", help="Project ID"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="Custom project directory"),
    min_rounds: Optional[int] = typer.Option(None, "--min-rounds", help="Minimum deep research rounds"),
    max_rounds: Optional[int] = typer.Option(None, "--max-rounds", help="Maximum deep research rounds"),
    max_sources: Optional[int] = typer.Option(None, "--max-sources", help="Maximum sources to ingest"),
    local_dir: Optional[List[Path]] = typer.Option(None, "--local", "-l", help="Local literature & dataset files or folders"),
    local_only: bool = typer.Option(False, "--local-only", help="Ingest strictly from --local without online search"),
) -> None:
    """Run L4 multi-round autonomous Deep Research (or local-only ingestion) and build RAPTOR topic tree."""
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
            local_only=local_only,
            vault=kb.vault,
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
    """Inspect L4 topic tree landscape, mounted datasets, and latest working memory."""
    settings = RSISettings()
    kb = _open_kb(settings, project)
    ctx = _ctx_m0()
    landscape = kb.info.get_landscape(ctx)
    datasets = kb.info.list_public_datasets(ctx)
    vault_entries = kb.vault.list_entries(ctx)
    console.print(
        Panel(
            f"Sources: {landscape.source_count} | Chunks: {landscape.chunk_count} | Claims: {landscape.claim_count}\n"
            f"Clusters: {len(landscape.clusters)} | Contradictions: {len(landscape.contradictions)}\n"
            f"Datasets Registered: {len(datasets)} | Vault Mounted Files: {len(vault_entries)}",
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


@app.command("ui")
def launch_ui(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host address"),
    port: int = typer.Option(8765, "--port", "-p", help="Server port"),
    no_demo: bool = typer.Option(False, "--no-demo", help="Skip seeding built-in demo study"),
    no_local_services: bool = typer.Option(
        False,
        "--no-local-services",
        help="Do not start the local Ollama embedding server on demand",
    ),
) -> None:
    """Launch the Scientific RSI Interactive Web UI & Knowledge Atlas."""
    import uvicorn

    from rsi.web import services
    from rsi.web.app import create_app

    settings = RSISettings()

    # Bring up the local embedding server only when we actually need it, and take it
    # back down on exit. Skipped entirely for remote or unset embedding endpoints.
    managed_ollama = False
    if not no_local_services and settings.embedding_base_url.strip():
        managed_ollama = services.ensure_running(settings.embedding_base_url)
        if not managed_ollama:
            console.print(
                "[yellow]提示：本地 Ollama 未能启动，将回退到内置本地向量（效果会下降）。[/yellow]"
            )

    web_app = create_app(settings=settings, auto_seed_demo=not no_demo)
    console.print(
        Panel(
            f"[bold green]Scientific RSI · 科研知识探索台已启动[/bold green]\n"
            f"访问地址：[bold cyan]http://{host}:{port}[/bold cyan]",
            title="Scientific RSI Web UI",
        )
    )

    cleanup = lambda: managed_ollama and services.stop(settings.embedding_base_url)
    # SIGTERM/SIGINT normally bypass `finally` (uvicorn re-raises on SIGINT, but a plain
    # SIGTERM just kills the process), so register explicit handlers as well.
    def _on_signal(signum: int, _frame: object) -> None:
        cleanup()
        raise SystemExit(128 + signum)

    previous = {sig: signal.signal(sig, _on_signal) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        uvicorn.run(web_app, host=host, port=port, log_level="warning")
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        cleanup()


if __name__ == "__main__":
    app()
