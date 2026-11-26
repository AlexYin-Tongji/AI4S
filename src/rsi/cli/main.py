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
from rsi.types import CallerContext, HAGDecision, ModuleRole, VariableRole

app = typer.Typer(name="rsi", help="Scientific RSI: Four-Tier KB & M0 Cold-Start CLI")
m0_app = typer.Typer(help="M0 Cold-Start & Human Alignment Gate commands")
kb_app = typer.Typer(help="Inspect Four-Tier Knowledge Base & Immutable Ledger")
app.add_typer(m0_app, name="m0")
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
