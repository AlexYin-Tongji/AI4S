"""Signed numerical program for scalar and one-dimensional spatial experiments."""

from __future__ import annotations

import ast
import keyword
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from rsi.anchor.numerical_python import Program


FUNCTIONS = {"abs", "min", "max", "sin", "cos", "exp", "log", "sqrt", "tanh"}
RUNTIME_NAMES = {"cell", "cells", "step", "steps", "noise", "pi"}


class ExperimentCondition(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    name: str = Field(min_length=1, max_length=100)
    parameters: dict[str, float] = Field(min_length=1, max_length=16)


class Measurement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=100)
    units: str = Field(min_length=1, max_length=100)
    expression: str
    aggregation: Literal["mean", "last_mean", "maximum", "minimum"]


ScoringMode = Literal["prediction_vs_simulation", "mechanism_ablation"]


class PythonExperiment(BaseModel):
    """Agent-authored numerical Python files, executed only by the workspace interpreter."""
    model_config = ConfigDict(extra="forbid")
    scientific_question: str = Field(min_length=3, max_length=2000)
    assumptions: list[str] = Field(min_length=1,max_length=20)
    hypothesis_links: dict[str,str] = Field(min_length=1,max_length=16)
    scoring_mode: ScoringMode = "prediction_vs_simulation"
    mechanism_ids: list[str] = Field(default_factory=list, max_length=16)
    conditions: list[ExperimentCondition] = Field(min_length=2,max_length=32)
    baseline_condition: str
    metric_name: str = Field(min_length=1,max_length=100)
    metric_units: str = Field(min_length=1,max_length=100)
    metric_definition: str = Field(min_length=3,max_length=1000)
    data_columns: dict[str,str] = Field(default_factory=dict,max_length=12)
    data_rows: int = Field(default=0,ge=0,le=8192)
    files: dict[str,str] = Field(min_length=1,max_length=8)

    @model_validator(mode="after")
    def check_program(self):
        prog = Program(self.files)
        if self.scoring_mode == "mechanism_ablation":
            if len(self.mechanism_ids) < 3 or len(set(self.mechanism_ids)) != len(self.mechanism_ids):
                raise ValueError("mechanism_ablation 模式必须在 mechanism_ids 中列出全部不重复的预注册假设 ID。")
            if ("experiment", "run_mechanism") not in prog.functions and ("experiment", "run") not in prog.functions:
                raise ValueError("mechanism_ablation 模式需定义 run_mechanism(mechanism_id, parameters, data, seed)。")
        elif ("experiment", "run") not in prog.functions:
            raise ValueError("prediction_vs_simulation 模式需在 experiment.py 定义 run(parameters, data, seed)。")
        if bool(self.data_columns) != bool(self.data_rows):
            raise ValueError("Specify data_rows and data_columns together when using a verified CSV.")
        names = [c.name for c in self.conditions]
        keys = set(self.conditions[0].parameters)
        if len(set(names)) != len(names) or self.baseline_condition not in names:
            raise ValueError("Give the baseline and each alternative a unique condition name.")
        if any(set(c.parameters) != keys for c in self.conditions):
            raise ValueError("All conditions must define the same parameters.")
        if len({tuple(sorted(c.parameters.items())) for c in self.conditions}) == 1:
            raise ValueError("Vary at least one parameter relative to the baseline.")
        return self


class ComputationalExperiment(BaseModel):
    """Each expression is executable Python arithmetic and returns one finite number."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    scientific_question: str = Field(min_length=3, max_length=2000)
    assumptions: list[str] = Field(min_length=1, max_length=20)
    hypothesis_links: dict[str, str] = Field(min_length=1, max_length=16)
    scoring_mode: Literal["prediction_vs_simulation"] = "prediction_vs_simulation"
    conditions: list[ExperimentCondition] = Field(min_length=2, max_length=32)
    baseline_condition: str
    cells: int = Field(ge=1, le=256)
    steps: int = Field(ge=1, le=10000)
    initial_state: dict[str, str] = Field(min_length=1, max_length=8)
    update_state: dict[str, str]
    metric: Measurement
    warmup_steps: int = Field(default=0, ge=0)
    # alias -> physical source column, read in original row order, one row per step.
    data_columns: dict[str, str] = Field(default_factory=dict, max_length=12)

    @model_validator(mode="after")
    def check_program(self):
        states = set(self.initial_state)
        params = set(self.conditions[0].parameters)
        if states != set(self.update_state):
            raise ValueError("initial_state and update_state must define identical state variables.")
        if any(set(c.parameters) != params for c in self.conditions):
            raise ValueError("All conditions must set the same parameters.")
        names = [c.name for c in self.conditions]
        if len(set(names)) != len(names) or self.baseline_condition not in names:
            raise ValueError("Conditions must have unique names and include the declared baseline.")
        if len({tuple(sorted(c.parameters.items())) for c in self.conditions}) < 2:
            raise ValueError("The treatment must change at least one parameter.")
        if self.warmup_steps >= self.steps or self.cells * self.steps * len(names) * len(states) > 500_000:
            raise ValueError("暖机期必须短于总步数；单种子实验最多允许 500000 次状态计算。")
        variables = [*states, *params, *self.data_columns]
        reserved = RUNTIME_NAMES | FUNCTIONS | {f"{side}_{s}" for s in states for side in ("left", "right")}
        if (len(set(variables)) != len(variables) or any(
            not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,31}", k) or keyword.iskeyword(k) or k in reserved
            for k in variables
        )):
            raise ValueError("State, parameter and data aliases must be unique simple identifiers.")
        base = RUNTIME_NAMES | params | set(self.data_columns)
        full = base | states | reserved
        used = set()
        for expression in self.initial_state.values():
            used.update(check_expression(expression, base))
        for expression in [*self.update_state.values(), self.metric.expression]:
            used.update(check_expression(expression, full))
        varied = {p for p in params if len({c.parameters[p] for c in self.conditions}) > 1}
        if not varied & used:
            raise ValueError("At least one varied parameter must be used by the signed experiment.")
        return self


def check_expression(source: str, names: set[str]) -> set[str]:
    """Only scalar arithmetic; model text cannot introduce statements, I/O, or objects."""
    if len(source) > 1000:
        raise ValueError("Expression exceeds 1000 characters.")
    try:
        tree = ast.parse(source, mode="eval")
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("Invalid Python arithmetic expression.") from exc
    allowed = (ast.Expression, ast.Load, ast.Name, ast.Constant, ast.BinOp, ast.UnaryOp, ast.BoolOp,
               ast.IfExp, ast.Compare, ast.Call, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod,
               ast.Pow, ast.USub, ast.UAdd, ast.And, ast.Or, ast.Not, ast.Lt, ast.LtE,
               ast.Gt, ast.GtE, ast.Eq, ast.NotEq)
    nodes = list(ast.walk(tree))
    if len(nodes) > 140:
        raise ValueError("Expression exceeds the numerical instruction limit.")
    for node in nodes:
        if not isinstance(node, allowed):
            raise ValueError(f"Numerical expression contains unsupported syntax {type(node).__name__}.")
        if isinstance(node, ast.Name) and node.id not in names | FUNCTIONS:
            raise ValueError(f"Unknown numerical symbol {node.id}.")
        if isinstance(node, ast.Constant) and (type(node.value) not in (float, int) or abs(node.value) > 1e12):
            raise ValueError("Only bounded numeric literals are allowed.")
        if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS or node.keywords):
            raise ValueError("Calls must use a supported mathematical function.")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if not isinstance(node.right, ast.Constant) or type(node.right.value) not in (int, float) or not 0 <= node.right.value <= 8:
                raise ValueError("Powers require a literal exponent between zero and eight.")
    return {n.id for n in nodes if isinstance(n, ast.Name)}


def semantic_program(spec: ComputationalExperiment) -> dict:
    """Identify numerical interventions independently of prose, ordering and seed choices."""
    def expr(source: str) -> str:
        return ast.dump(ast.parse(source, mode="eval"), include_attributes=False)
    return {
        "cells": spec.cells, "steps": spec.steps, "warmup": spec.warmup_steps,
        "initial": {k: expr(v) for k, v in spec.initial_state.items()},
        "update": {k: expr(v) for k, v in spec.update_state.items()},
        "interventions": sorted(sorted(c.parameters.items()) for c in spec.conditions),
        "metric": [expr(spec.metric.expression), spec.metric.aggregation], "columns": spec.data_columns,
    }
