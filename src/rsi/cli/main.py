"""Rich interactive CLI for Scientific RSI (M0 Cold-Start, HAG 5-Card Review, KB & Ledger Inspection)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import List, Optional
from uuid import uuid4

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from rsi.config import RSISettings
from rsi.kb.manager import KnowledgeBase
from rsi.kb.models import VariableNode
from rsi.m0.pipeline import M0ColdStartPipeline
from rsi.m0.schemas import (
    CalibrationPackage,
    HumanRevisionPatch,
    NodeMergeInstruction,
)
from rsi.m1 import CharterNotLockedError, M1EntryReason, M1ProblemFramingPipeline, M1RunRequest
from rsi.m2 import M2HypothesisPipeline, M2RunRequest, MissingObjectiveError
from rsi.m6 import M6EpochRequest, M6MetaEvolutionPipeline
from rsi.orchestrator import InnerLoopConfig, InnerLoopOrchestrator
from rsi.types import CallerContext, HAGDecision, ModuleRole, VariableRole
from rsi.ui.demo_mock import build_demo_gateway_and_router

app = typer.Typer(name="rsi", help="Scientific RSI: Four-Tier KB & Bi-Level Discovery CLI")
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
) -> None:
    """Launch M0 Cold-Start from a one-sentence scientific question."""
    settings = RSISettings()
    pid = project_id or f"proj_{uuid4().hex[:8]}"
    pipeline = M0ColdStartPipeline.from_settings(settings, project_id=pid)

    console.print(f"[cyan]启动 M0 冷启动流水线[/cyan] · project_id=[bold]{pid}[/bold]")
    result = asyncio.run(pipeline.start(query))
    _render_calibration_package(result.calibration_package)

    if non_interactive:
        console.print(
            f"\n[green]校准包已保存至[/green]: {settings.project_dir(pid) / 'calibration_package_r0.md'}"
        )
        return

    while result.status == "AWAITING_HAG":
        patch = _prompt_human_patch(result.calibration_package)
        result = asyncio.run(pipeline.submit_human_feedback(patch))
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
    demo: bool = typer.Option(False, "--demo", help="使用内置离线演示模型"),
) -> None:
    """Run Module 1 (Problem Framing) to score subgraphs, sparsely wake T3, and output InquiryObjective."""
    settings = RSISettings()
    llm = build_demo_gateway_and_router()[0] if demo else None
    pipeline = M1ProblemFramingPipeline.from_settings(settings, project_id=project_id, llm=llm)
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
    demo: bool = typer.Option(False, "--demo", help="使用内置离线演示模型"),
) -> None:
    """Run Module 2: generate competing hypotheses + H0, verify in prior sandbox, dedup, critique & lock SHA-256."""
    settings = RSISettings()
    llm = build_demo_gateway_and_router()[0] if demo else None
    pipeline = M2HypothesisPipeline.from_settings(settings, project_id=project_id, llm=llm)
    try:
        pkg = asyncio.run(
            pipeline.run(M2RunRequest(objective_id=objective_id, supersedes_id=supersedes_id))
        )
    except (CharterNotLockedError, MissingObjectiveError) as exc:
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
    max_iter: int = typer.Option(3, "--max-iter", "-n", help="最大内环迭代次数"),
    demo: bool = typer.Option(False, "--demo", help="使用内置离线演示模型"),
) -> None:
    """Execute closed M1 -> M2 -> M3 -> M4 -> M5 scientific discovery loop."""
    settings = RSISettings()
    llm = build_demo_gateway_and_router()[0] if demo else None
    orch = InnerLoopOrchestrator.from_settings(settings, project_id=project_id, llm=llm)
    summary = asyncio.run(orch.run(InnerLoopConfig(initial_budget=budget, max_iterations=max_iter)))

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


@m6_app.command("evolve")
def m6_evolve(
    block_id: str = typer.Option("m0.scoper.system", "--block", help="目标 # EVOLVE-BLOCK ID"),
    demo: bool = typer.Option(False, "--demo", help="使用内置离线演示模型"),
) -> None:
    """Run one M6 outer-loop meta-evolution epoch (HGM clade + Dual-Set Non-Inferiority Gate)."""
    settings = RSISettings()
    llm = build_demo_gateway_and_router()[0] if demo else None
    pipeline = M6MetaEvolutionPipeline.from_settings(settings, llm=llm)
    res = asyncio.run(pipeline.run_epoch(M6EpochRequest(target_block_id=block_id)))
    console.print(
        Panel.fit(
            f"[bold cyan]M6 纪元进化完成 ({res.epoch_id})[/bold cyan]\n"
            f"目标块：{res.target_block_id} | 选中父节点：{res.selected_parent_id}\n"
            f"D_in 平均增益：{res.gate_report.d_in_mean_delta:+.4f} (95% CI Low: {res.gate_report.d_in_ci95_low:+.4f})\n"
            f"双集零退化门控：{'PASSED -> 晋升 v' + str(res.new_registry_version) if res.promoted_to_registry else 'REJECTED'}",
            border_style="green" if res.promoted_to_registry else "red",
        )
    )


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
