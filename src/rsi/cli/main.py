"""Rich interactive CLI for Scientific RSI (M0 Cold-Start, HAG 5-Card Review, KB & Ledger Inspection)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import List, Optional
from uuid import uuid4

import typer
from fastapi import HTTPException
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from rsi.config import RSISettings
from rsi.kb.manager import KnowledgeBase
from rsi.kb.models import VariableNode
from rsi.limits import MAX_INNER_ITERATIONS, MIN_AGENT_ROUNDS, MIN_INNER_ITERATIONS
from rsi.m0.schemas import (
    CalibrationPackage,
    HumanRevisionPatch,
    M0RunResult,
    NodeMergeInstruction,
)
from rsi.m1 import CharterNotLockedError, M1EntryReason, M1ProblemFramingPipeline, M1RunRequest
from rsi.m2 import DuplicateHypothesisError, M2HypothesisPipeline, M2RunRequest, MissingObjectiveError, ReviewRequiredError, SandboxValidationError
from rsi.m6 import BenchmarkEvidence, M6CampaignRequest, M6EpochRequest, M6MetaEvolutionPipeline
from rsi.orchestrator import InnerLoopRunSummary
from rsi.types import CallerContext, HAGDecision, ModuleRole, VariableRole
from rsi.ui.settings_store import SettingsStore
from rsi.ui.server import ResearchRunRequest, create_app

app = typer.Typer(name="rsi", help="Scientific RSI: Four-Tier KB & Bi-Level Discovery CLI", pretty_exceptions_show_locals=False)
m0_app = typer.Typer(help="M0 Cold-Start & Human Alignment Gate commands")
m1_app = typer.Typer(help="M1 Problem Framing & Local Subgraph Activation commands")
m2_app = typer.Typer(help="M2 Candidate Hypothesis Generation & Preregistration commands")
loop_app = typer.Typer(help="M1-M5 Inner-Loop Scientific Discovery Orchestrator")
m6_app = typer.Typer(help="M6 Outer-Loop Meta-Evolution (HGM + Dual-Set Gate)")
kb_app = typer.Typer(help="Inspect Four-Tier Knowledge Base & Immutable Ledger")
app.add_typer(m0_app, name="m0")
app.add_typer(m1_app, name="m1")
app.add_typer(m2_app, name="m2")
app.add_typer(loop_app, name="loop")
app.add_typer(m6_app, name="m6")
app.add_typer(kb_app, name="kb")

console = Console()


def _runtime_settings() -> RSISettings:
    env = RSISettings()
    return SettingsStore(data_dir=env.data_dir, env_settings=env).to_runtime_rsi_settings()


async def _research_result(service, **parameters) -> dict:
    try:
        run = await service.run_research(ResearchRunRequest(**parameters), local_dataset_paths=True)
    except (HTTPException, ValueError, OSError) as exc:
        console.print(str(exc.detail) if isinstance(exc, HTTPException) else str(exc), style="red", markup=False)
        raise typer.Exit(code=1) from exc
    console.print(f"运行记录 {run['run_id']}", markup=False)
    if run.get("artifact_error"):
        console.print(str(run["artifact_error"]), style="yellow", markup=False)
    if run["status"] == "needs_revision":
        console.print(f"候选待修订：{run['stop_reason']}", style="yellow", markup=False)
        raise typer.Exit(code=0)
    if run["status"] != "completed":
        console.print(run["error"] or run["stop_reason"] or run["status"], style="red", markup=False)
        raise typer.Exit(code=1)
    return run["result"]


def _render_calibration_package(pkg: CalibrationPackage) -> None:
    console.print(
        Panel.fit(
            f"[bold cyan]M0 冷启动校准包[/bold cyan] · 项目 [bold]{pkg.project_id}[/bold] · 第 {pkg.revision_round} 轮",
            border_style="cyan",
        )
    )
    console.print(Markdown(pkg.to_markdown()))


def _prompt_human_patch(pkg: CalibrationPackage) -> HumanRevisionPatch:
    console.print("\n[bold yellow]=== M0-4 人机校准门控 (HAG) ===[/bold yellow]")
    decision_str = Prompt.ask(
        "请选择门控操作",
        choices=["APPROVE", "REVISE", "STOP"],
        default="APPROVE",
    )
    decision = HAGDecision(decision_str)

    selected_slots: dict[str, str] = {}
    if decision in (HAGDecision.APPROVE, HAGDecision.REVISE):
        for slot in pkg.card1_scope.ambiguity_slots:
            current = pkg.card1_scope.current_slot_selections.get(slot.slot_id, slot.default_for_draft)
            console.print(f"\n[bold]槽位 `{slot.slot_id}`[/bold]：{slot.question}")
            for i, opt in enumerate(slot.candidate_options, 1):
                console.print(f"  [{i}] {opt}")
            ans = Prompt.ask(
                f"输入选项编号或自定义文本（回车保持当前: {current}）",
                default="",
            ).strip()
            if ans:
                if ans.isdigit() and 1 <= int(ans) <= len(slot.candidate_options):
                    selected_slots[slot.slot_id] = slot.candidate_options[int(ans) - 1]
                else:
                    selected_slots[slot.slot_id] = ans

    merge_instructions: List[NodeMergeInstruction] = []
    add_vars: List[VariableNode] = []
    remove_ids: List[str] = []
    ban_ids: List[str] = []
    upload_paths: List[str] = []
    delta_queries: List[str] = []

    if decision in (HAGDecision.APPROVE, HAGDecision.REVISE):
        merge_raw = Prompt.ask(
            "合并变量？格式: id1,id2->new_id:新名称（回车跳过）", default=""
        ).strip()
        if merge_raw and "->" in merge_raw:
            left, right = merge_raw.split("->", 1)
            src_ids = [x.strip() for x in left.split(",") if x.strip()]
            new_id, _, new_name = right.partition(":")
            merge_instructions.append(
                NodeMergeInstruction(
                    source_node_ids=src_ids,
                    new_node_id=new_id.strip(),
                    new_name=(new_name or new_id).strip(),
                )
            )

        add_raw = Prompt.ask(
            "新增变量？格式: node_id:名称（回车跳过）", default=""
        ).strip()
        if add_raw:
            nid, _, nname = add_raw.partition(":")
            add_vars.append(
                VariableNode(
                    node_id=nid.strip(),
                    name=(nname or nid).strip(),
                    role=VariableRole.OBSERVABLE,
                    origin="HUMAN_HAG",
                )
            )

        rm_raw = Prompt.ask("删除变量 ID（逗号分隔，回车跳过）", default="").strip()
        if rm_raw:
            remove_ids = [x.strip() for x in rm_raw.split(",") if x.strip()]

        ban_raw = Prompt.ask("剔除低质 T3 信源 ID（逗号分隔，回车跳过）", default="").strip()
        if ban_raw:
            ban_ids = [x.strip() for x in ban_raw.split(",") if x.strip()]

        upload_raw = Prompt.ask("挂载私有数据文件路径 CSV/JSON（回车跳过）", default="").strip()
        if upload_raw:
            upload_paths = [upload_raw]

    if decision == HAGDecision.REVISE:
        dq_raw = Prompt.ask("Delta 补检查询词（分号分隔，回车跳过）", default="").strip()
        if dq_raw:
            delta_queries = [x.strip() for x in dq_raw.split(";") if x.strip()]

    return HumanRevisionPatch(
        decision=decision,
        selected_slots=selected_slots,
        add_variables=add_vars,
        remove_variable_ids=remove_ids,
        merge_instructions=merge_instructions,
        ban_source_ids=ban_ids,
        upload_dataset_paths=upload_paths,
        delta_search_queries=delta_queries,
    )


@m0_app.command("start")
def m0_start(
    query: str = typer.Argument(..., help="一句话开放科研需求"),
    project_id: Optional[str] = typer.Option(None, "--project", "-p", help="项目 ID"),
    non_interactive: bool = typer.Option(False, "--non-interactive", help="仅生成校准包并暂停"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", help="本次研究专用的绝对目录"),
) -> None:
    """Launch M0 Cold-Start from a one-sentence scientific question."""
    asyncio.run(_run_m0(query, project_id, non_interactive, workspace))


async def _run_m0(query: str, project_id: Optional[str], non_interactive: bool, workspace: Optional[Path] = None) -> None:
    settings = RSISettings()
    service = create_app(settings.data_dir).state
    pid = project_id or f"proj_{uuid4().hex[:8]}"

    console.print(f"[cyan]启动 M0 冷启动流水线[/cyan] · project_id=[bold]{pid}[/bold]")
    result = M0RunResult.model_validate(await _research_result(service, kind="m0", project_id=pid,
                                                               query_raw=query, workspace_dir=workspace))
    _render_calibration_package(result.calibration_package)

    if non_interactive:
        console.print(
            f"\n[green]校准包已保存至[/green]: {settings.project_dir(pid) / 'calibration_package_r0.md'}"
        )
        return

    await _review_m0(service, result)


@m0_app.command("review")
def m0_review(project_id: str = typer.Argument(..., help="继续待校准的项目")) -> None:
    """Resume review of the saved calibration package."""
    async def review():
        service = create_app(RSISettings().data_dir).state
        try:
            result = M0RunResult.model_validate(await service.read_calibration(project_id))
        except (HTTPException, ValueError, RuntimeError, OSError) as exc:
            console.print(str(exc.detail) if isinstance(exc, HTTPException) else str(exc), style="red", markup=False)
            raise typer.Exit(code=1) from exc
        _render_calibration_package(result.calibration_package)
        await _review_m0(service, result)
    asyncio.run(review())


async def _review_m0(service, result: M0RunResult) -> None:
    while result.status == "AWAITING_HAG":
        patch = _prompt_human_patch(result.calibration_package)
        result = M0RunResult.model_validate(await _research_result(service, kind="feedback",
                                                                   project_id=result.project_id, patch=patch))
        if result.status == "AWAITING_HAG":
            _render_calibration_package(result.calibration_package)

    if result.status == "APPROVED_READY_FOR_M1":
        console.print(
            Panel.fit(
                f"[bold green]M0 校准完成，KB_v0 已冻结！[/bold green]\n"
                f"Charter Hash: {result.charter.charter_hash if result.charter else ''}\n"
                f"KB_v0 Hash  : {result.kb_v0_snapshot.content_hash if result.kb_v0_snapshot else ''}\n"
                f"Alignment F1: {result.alignment_diff.alignment_f1 if result.alignment_diff else ''}",
                border_style="green",
            )
        )
    elif result.status == "STOPPED_WITH_REPORT":
        console.print(Panel.fit("[bold yellow]已按 STOP 路径生成探索性证据综合报告[/bold yellow]"))
        if result.exploratory_report_md:
            console.print(Markdown(result.exploratory_report_md))


@m1_app.command("frame")
def m1_frame(
    project_id: str = typer.Argument(..., help="已完成 M0 冻结的项目 ID"),
    entry: M1EntryReason = typer.Option(
        M1EntryReason.NORMAL_ADVANCE, "--entry", "-e", help="M1 入口场景"
    ),
    infeasible_channel: List[str] = typer.Option(
        [], "--infeasible-channel", help="已不可行的实证通道（可重复传入）"
    ),
    top_k: int = typer.Option(4, "--top-k", min=3, max=5, help="T3 按需稀疏唤醒条数 (3-5)"),
) -> None:
    """Run Module 1 (Problem Framing) to score subgraphs, sparsely wake T3, and output InquiryObjective."""
    settings = _runtime_settings()
    pipeline = M1ProblemFramingPipeline.from_settings(settings, project_id=project_id)
    try:
        obj = asyncio.run(
            pipeline.run(
                M1RunRequest(
                    entry_reason=entry,
                    infeasible_channels=infeasible_channel,
                    t3_top_k=top_k,
                )
            )
        )
    except CharterNotLockedError as exc:
        console.print(f"[bold red]门控拦截：[/bold red]{exc}")
        raise typer.Exit(code=1)

    tbl = Table(title=f"M1 候选子图认知张力排名（项目：{project_id} · 第 {obj.round_index} 轮）")
    tbl.add_column("Subgraph ID", style="cyan")
    tbl.add_column("类型")
    tbl.add_column("ū", justify="right")
    tbl.add_column("Conflict", justify="right")
    tbl.add_column("Anom", justify="center")
    tbl.add_column("Stag", justify="right")
    tbl.add_column("Priority(g)", style="bold green", justify="right")
    for c in obj.candidate_rankings[:8]:
        mark = "★ " if c.subgraph_id == obj.selected_subgraph_id else ""
        tbl.add_row(
            f"{mark}{c.subgraph_id}",
            c.kind,
            f"{c.tension.mean_u:.2f}",
            f"{c.tension.mean_conflict:.2f}",
            "YES" if c.tension.has_anomaly else "no",
            str(c.tension.n_stagnant),
            f"{c.tension.priority_score:.4f}",
        )
    console.print(tbl)
    console.print(
        Panel.fit(
            f"[bold green]InquiryObjective ({obj.objective_id})[/bold green]\n"
            f"子问题：{obj.problem_statement}\n"
            f"收敛轨道：{obj.convergence_track.value} | 推荐通道：{obj.recommended_channel}\n"
            f"最小充分节点：{', '.join(obj.minimal_sufficient_node_ids)}\n"
            f"稀疏唤醒 T3：{len(obj.t3_evidence_briefs)} 条 | T0 复核警报：{'是' if obj.t0_review_alert else '否'}\n"
            f"Objective Hash：{obj.objective_hash}",
            border_style="green",
        )
    )


@m2_app.command("propose")
def m2_propose(
    project_id: str = typer.Argument(..., help="已完成 M1 问题界定的项目 ID"),
    objective_id: Optional[str] = typer.Option(None, "--objective", "-o", help="指定 M1 Objective ID（默认最新）"),
    supersedes_id: Optional[str] = typer.Option(None, "--supersedes", help="显式指定替代的历史 HypothesisSet ID"),
    revisions: int = typer.Option(MIN_INNER_ITERATIONS, "--revisions", min=MIN_AGENT_ROUNDS, max=50, help="候选修订次数上限"),
) -> None:
    """Run Module 2: generate competing hypotheses + H0, verify in prior sandbox, dedup, critique & lock SHA-256."""
    settings = _runtime_settings()
    pipeline = M2HypothesisPipeline.from_settings(settings, project_id=project_id)
    try:
        pkg = asyncio.run(
            pipeline.run(M2RunRequest(objective_id=objective_id, supersedes_id=supersedes_id, max_revision_rounds=revisions))
        )
    except (CharterNotLockedError, MissingObjectiveError, DuplicateHypothesisError, ReviewRequiredError, SandboxValidationError) as exc:
        console.print(f"[bold red]门控拦截：[/bold red]{exc}")
        raise typer.Exit(code=1)

    hs = pkg.hypothesis_set
    tbl = Table(title=f"M2 不可变预注册竞争假设群 ({hs.hypothesis_set_id})")
    tbl.add_column("HID", style="cyan")
    tbl.add_column("角色")
    tbl.add_column("先验权重", justify="right")
    tbl.add_column("探针分布 p(y|H,ξ)")
    tbl.add_column("模型路径")
    for h in hs.competing_hypotheses:
        tbl.add_row(
            h.hid,
            h.role.value,
            f"{h.prior_weight:.2f}",
            str([round(x, 3) for x in h.probe_predictive_dist]),
            h.model_program_ref,
        )
    console.print(tbl)
    console.print(
        Panel.fit(
            f"[bold green]已锁定 T2 预注册账本[/bold green]\n"
            f"Preregistration Hash: {hs.preregistration_hash}\n"
            f"Parent Objective    : {pkg.parent_objective_id}\n"
            f"反方审查结论        : {pkg.critique_report.verdict}（修订 {pkg.revision_rounds_used} 轮）",
            border_style="green",
        )
    )


@loop_app.command("run")
def loop_run(
    project_id: str = typer.Argument(..., help="已完成 M0 冻结的项目 ID"),
    budget: float = typer.Option(60.0, "--budget", "-b", help="初始实证预算"),
    max_iter: int = typer.Option(MIN_INNER_ITERATIONS, "--max-iter", "-n", min=MIN_INNER_ITERATIONS, max=MAX_INNER_ITERATIONS, help="最大内环迭代次数"),
    objective: Optional[str] = typer.Option(None, "--objective", help="沿用指定的 M1 目标及其待修订草案"),
    hypotheses: Optional[str] = typer.Option(None, "--hypotheses", help="沿用指定的已审查假设集和实验记录"),
) -> None:
    """Execute closed M1 -> M2 -> M3 -> M4 -> M5 scientific discovery loop."""
    settings = RSISettings()
    if objective and hypotheses:
        raise typer.BadParameter("请选择一个恢复位置：--objective 或 --hypotheses。")
    service = create_app(settings.data_dir).state
    summary = InnerLoopRunSummary.model_validate(asyncio.run(_research_result(
        service, kind="inner_loop", project_id=project_id, initial_budget=budget, max_iterations=max_iter,
        resume_objective_id=objective, resume_hypothesis_set_id=hypotheses)))

    tbl = Table(title=f"内环 M1–M5 执行轨迹 ({project_id})")
    tbl.add_column("轮次", justify="right")
    tbl.add_column("HypothesisSet")
    tbl.add_column("Protocol")
    tbl.add_column("Verdict", style="bold green")
    tbl.add_column("Route")
    tbl.add_column("KL (bits)", justify="right")
    tbl.add_column("剩余预算", justify="right")
    for it in summary.iterations:
        tbl.add_row(
            str(it.iteration),
            it.hypothesis_set_id,
            it.protocol_id,
            it.verdict.value,
            it.next_route.value,
            f"{it.realized_kl_bits:.3f}",
            f"{it.budget_after:.1f}",
        )
    console.print(tbl)
    console.print(f"{summary.final_route.value} · {summary.stop_reason}", markup=False)
    if summary.latest_telemetry and (folder := summary.latest_telemetry.metrics.get("experiment_directory")):
        console.print(str(settings.project_dir(project_id) / folder), markup=False)


@m6_app.command("campaign")
def m6_campaign(
    block_id: str = typer.Option("m0.scoper.system", "--block", help="要改进的模块提示块"),
    max_epochs: int = typer.Option(MIN_AGENT_ROUNDS, "--max-epochs", min=MIN_AGENT_ROUNDS, help="外环最多轮数"),
) -> None:
    pipeline = M6MetaEvolutionPipeline.from_settings(_runtime_settings())
    campaign = asyncio.run(pipeline.start_campaign(M6CampaignRequest(target_block_id=block_id, max_epochs=max_epochs)))
    console.print(f"{campaign.campaign_id} · {campaign.status} · 已评测 {campaign.completed_epochs}/{campaign.max_epochs}")
    if campaign.epochs:
        pending = campaign.epochs[-1]
        console.print(f"{pending.epoch_id} · 基线 {pending.baseline_hash} · 候选 {pending.candidate_hash}")


@m6_app.command("advance")
def m6_advance(
    campaign_id: str = typer.Argument(...),
    evidence: Optional[Path] = typer.Option(None, "--evidence", exists=True, dir_okay=False, help="本轮的独立双集评测报告 JSON"),
) -> None:
    pipeline = M6MetaEvolutionPipeline.from_settings(_runtime_settings())
    measured = BenchmarkEvidence.model_validate_json(evidence.read_text(encoding="utf-8")) if evidence else None
    campaign = asyncio.run(pipeline.advance_campaign(campaign_id, evidence=measured))
    console.print(f"{campaign.campaign_id} · {campaign.status} · 已评测 {campaign.completed_epochs}/{campaign.max_epochs}")
    if campaign.epochs:
        pending = campaign.epochs[-1]
        console.print(f"{pending.epoch_id} · 基线 {pending.baseline_hash} · 候选 {pending.candidate_hash}")


@m6_app.command("stop")
def m6_stop(campaign_id: str = typer.Argument(...)) -> None:
    campaign = M6MetaEvolutionPipeline.from_settings(_runtime_settings()).stop_campaign(campaign_id)
    console.print(f"{campaign.campaign_id} · {campaign.status}")


@m6_app.command("evolve")
def m6_evolve(
    block_id: str = typer.Option("m0.scoper.system", "--block", help="目标 # EVOLVE-BLOCK ID"),
) -> None:
    """Run one M6 outer-loop meta-evolution epoch (HGM clade + Dual-Set Non-Inferiority Gate)."""
    settings = _runtime_settings()
    pipeline = M6MetaEvolutionPipeline.from_settings(settings)
    res = asyncio.run(pipeline.run_epoch(M6EpochRequest(target_block_id=block_id)))
    if res.gate_report is None:
        console.print(Panel.fit(
            f"候选版本 {res.candidate_node.node_id} 已登记，等待独立基准评测。\n"
            f"评测轮次：{res.epoch_id}\n基线摘要：{res.baseline_hash}\n候选摘要：{res.candidate_hash}",
            title=res.target_block_id,
        ))
        return
    console.print(
        Panel.fit(
            f"[bold cyan]M6 纪元进化完成 ({res.epoch_id})[/bold cyan]\n"
            f"目标块：{res.target_block_id} | 选中父节点：{res.selected_parent_id}\n"
            f"D_in 平均增益：{res.gate_report.d_in_mean_delta:+.4f} (95% CI Low: {res.gate_report.d_in_ci95_low:+.4f})\n"
            f"双集零退化门控：{'PASSED -> 晋升 v' + str(res.new_registry_version) if res.promoted_to_registry else 'REJECTED'}",
            border_style="green" if res.promoted_to_registry else "red",
        )
    )


@m6_app.command("evaluate")
def m6_evaluate(
    epoch_id: str = typer.Argument(..., help="已登记的 M6 候选轮次"),
    evidence: Path = typer.Argument(..., exists=True, dir_okay=False, help="独立评测结果 JSON 文件"),
) -> None:
    """对已登记的候选版本应用独立评测得分。"""
    try:
        measured = BenchmarkEvidence.model_validate_json(evidence.read_text(encoding="utf-8"))
        result = M6MetaEvolutionPipeline.from_settings(_runtime_settings()).evaluate_epoch(epoch_id, measured)
    except (OSError, KeyError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print(f"评测轮次 {result.epoch_id} · {result.status} · 评测记录 {result.evaluation_ref}")


@kb_app.command("inspect")
def kb_inspect(
    project_id: str = typer.Argument(..., help="项目 ID"),
) -> None:
    """Inspect T0-T3 state and verify immutable event ledger hash-chain integrity."""
    settings = RSISettings()
    kb = KnowledgeBase(project_id=project_id, project_dir=settings.project_dir(project_id))
    ctx = CallerContext(role=ModuleRole.ANCHOR)

    integrity = kb.ledger.verify_chain_integrity()
    t1 = kb.t1.replay(ctx)
    sources = kb.t3.list_sources(ctx, include_banned=False)
    conflicts = kb.t2.list_open_conflicts(ctx)
    charter = kb.t0.get_charter(ctx)

    table = Table(title=f"Knowledge Base Summary ({project_id})")
    table.add_column("Layer / Check", style="cyan")
    table.add_column("Status / Count", style="white")
    table.add_row("Ledger Hash Chain", f"{'OK' if integrity.ok else 'BROKEN'} ({integrity.total_events} events)")
    table.add_row("T0 Charter Locked", "YES" if charter else "NO (DRAFT_PENDING_HUMAN)")
    table.add_row("T1 Active Nodes / Edges", f"{len(t1.active_nodes())} nodes / {len(t1.active_edges())} edges")
    table.add_row("T2 Open Conflicts", str(len(conflicts)))
    table.add_row("T3 Active Sources", str(len(sources)))
    table.add_row("Vault Private Datasets", str(len(kb.vault.list_entries(ctx))))
    console.print(table)


@app.command("ui")
def launch_ui(
    host: str = typer.Option("127.0.0.1", "--host", help="Web UI 绑定地址"),
    port: int = typer.Option(8080, "--port", "-p", help="Web UI 端口"),
    no_browser: bool = typer.Option(False, "--no-browser", help="不自动打开浏览器"),
) -> None:
    """Launch the local Scientific RSI Web UI (Model Config + M0 5-Card Workbench + KB Inspector)."""
    import threading
    import webbrowser
    import uvicorn
    from rsi.ui.server import create_app

    url = f"http://{host}:{port}"
    console.print(
        Panel.fit(
            f"[bold cyan]Scientific RSI 本地 Web 工作台已启动[/bold cyan]\n"
            f"访问地址：[bold underline]{url}[/bold underline]\n"
            f"包含：大模型端点池与角色路由配置 · M0 5张校准卡工作台 · 四层知识库与哈希链审计",
            border_style="cyan",
        )
    )
    if not no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(create_app(), host=host, port=port, log_level="info")


if __name__ == "__main__":
    app()
