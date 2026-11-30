"""L1 Dual-Channel Compiler: Machine-Checkable Contract + High-Signal LLM Prompt Prefix."""

from __future__ import annotations

from typing import Any, Dict, List

from rsi.kb.formal.dimensions import parse_unit_to_dimension
from rsi.kb.formal.models import FormalProblemSpec


def compile_formal_prompt_block(spec: FormalProblemSpec) -> str:
    """Compile FormalProblemSpec P = (D, X, Y, C, O) into a compact, zero-ambiguity Markdown LLM prefix."""
    d = spec.domain_space
    lines: List[str] = [
        f"## L1 形式化问题规范（Spec v{spec.version} · 范式 `{spec.paradigm.value}`）",
        f"- **原始研究课题**：{spec.query_raw}",
        f"- **适用域 D**：对象/系统={d.system_or_population} | 场景={d.scenario} | 环境/地域={d.region_or_environment} | 时间={d.time_window}",
    ]
    if d.regime_bounds:
        rb = "；".join(f"{k}={v}" for k, v in d.regime_bounds.items())
        lines.append(f"- **边界条件**：{rb}")
    if d.exclusions:
        lines.append(f"- **明确排除**：{'；'.join(d.exclusions)}")

    if spec.symbols:
        lines.append("\n### 规范类型化符号表（严禁自造冲突变量或混用量纲）")
        for sym in spec.symbols[:20]:
            dim = sym.dimension or parse_unit_to_dimension(sym.unit)
            dim_lbl = f"[{dim.short_label()}]" if dim else ""
            bounds = ""
            if sym.domain_min is not None or sym.domain_max is not None:
                lo = "-∞" if sym.domain_min is None else f"{sym.domain_min:g}"
                hi = "+∞" if sym.domain_max is None else f"{sym.domain_max:g}"
                bounds = f", range=[{lo}, {hi}]"
            latex = f" ({sym.latex_symbol})" if sym.latex_symbol else ""
            aliases = f" | 别名: {', '.join(sym.aliases[:4])}" if sym.aliases else ""
            lines.append(
                f"- `{sym.code_identifier}`{latex} **{sym.canonical_name}** "
                f"(`{sym.value_type.value}`, unit=`{sym.unit}` {dim_lbl}{bounds})：{sym.definition}{aliases}"
            )

    sym_lookup = {s.symbol_id: s.code_identifier for s in spec.symbols}
    interventions = [sym_lookup.get(i, i) for i in spec.intervention_symbol_ids]
    primary = sym_lookup.get(spec.primary_metric_symbol_id, spec.primary_metric_symbol_id)
    lines.append("\n### 数学问题元组 P = (D, X, Y, C, O)")
    lines.append(f"- **可控干预空间 X**：`{', '.join(interventions) or '待定'}`")
    lines.append(f"- **主目标指标 Y**：`{primary or '待定'}`（目标方向：`{spec.objective_direction}`）")
    if spec.baseline_definition:
        lines.append(f"- **公平基线标准**：{spec.baseline_definition}")
    if spec.guardrails:
        gr_str = "；".join(
            f"`{sym_lookup.get(g.symbol_id, g.symbol_id)}`: {g.requirement}"
            + (f" (`{g.threshold_expr}`)" if g.threshold_expr else "")
            for g in spec.guardrails
        )
        lines.append(f"- **硬性护栏指标**：{gr_str}")

    if spec.operational_contracts:
        lines.append("\n### 构念操作化契约")
        for opc in spec.operational_contracts[:8]:
            t_code = sym_lookup.get(opc.target_symbol_id, opc.target_symbol_id)
            f_str = f" = `{opc.formula_expr}`" if opc.formula_expr else ""
            lines.append(
                f"- **{opc.construct_name}** → `{t_code}`{f_str}（通道：`{opc.empirical_channel}`；协议：{opc.measurement_protocol}）"
            )

    hard_c = [c for c in spec.constraints if c.is_hard_invariant]
    soft_c = [c for c in spec.constraints if not c.is_hard_invariant]
    if hard_c:
        lines.append("\n### 硬性不变式与公理（Hard Invariants · 不可违背）")
        for idx, c in enumerate(hard_c[:10], 1):
            expr = f" [`{c.expression}`]" if c.expression else ""
            lines.append(f"{idx}. **{c.name}** ({c.kind.value}){expr}：{c.description}")
    if soft_c:
        lines.append("\n### 工作假设（Working Assumptions · 可被充分反例挑战修订）")
        for idx, c in enumerate(soft_c[:8], 1):
            expr = f" [`{c.expression}`]" if c.expression else ""
            lines.append(f"{idx}. **{c.name}**{expr}：{c.description}")

    return "\n".join(lines).strip()


def export_machine_contract(spec: FormalProblemSpec) -> Dict[str, Any]:
    """Export deterministic machine-checkable JSON contract for L2/L3 validators and code runners."""
    symbols_out = []
    for sym in spec.symbols:
        dim = sym.dimension or parse_unit_to_dimension(sym.unit)
        symbols_out.append(
            {
                "symbol_id": sym.symbol_id,
                "code_identifier": sym.code_identifier,
                "canonical_name": sym.canonical_name,
                "value_type": sym.value_type.value,
                "unit": sym.unit,
                "dimension": dim.short_label() if dim else "unknown",
                "domain_min": sym.domain_min,
                "domain_max": sym.domain_max,
                "linked_world_node_id": sym.linked_world_node_id,
            }
        )
    return {
        "spec_id": spec.spec_id,
        "version": spec.version,
        "spec_hash": spec.spec_hash,
        "paradigm": spec.paradigm.value,
        "domain_space": spec.domain_space.model_dump(mode="json"),
        "symbols": symbols_out,
        "intervention_symbol_ids": list(spec.intervention_symbol_ids),
        "primary_metric_symbol_id": spec.primary_metric_symbol_id,
        "objective_direction": spec.objective_direction,
        "guardrails": [g.model_dump(mode="json") for g in spec.guardrails],
        "hard_invariants": [c.model_dump(mode="json") for c in spec.constraints if c.is_hard_invariant],
        "working_assumptions": [c.model_dump(mode="json") for c in spec.constraints if not c.is_hard_invariant],
    }
