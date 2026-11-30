"""Cross-Disciplinary Unit Parser & Deterministic AST Dimensional Homogeneity Checker."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from rsi.kb.formal.models import DimensionVector

# Atomic cross-disciplinary unit definitions (SI + CS/AI + Bio/Chem + Econ)
_ATOMIC_UNITS: Dict[str, DimensionVector] = {
    # Dimensionless / ratios / pH
    "1": DimensionVector(),
    "": DimensionVector(),
    "dimensionless": DimensionVector(),
    "unitless": DimensionVector(),
    "ratio": DimensionVector(),
    "proportion": DimensionVector(),
    "prob": DimensionVector(),
    "probability": DimensionVector(),
    "%": DimensionVector(),
    "percent": DimensionVector(),
    "ph": DimensionVector(),
    "ppl": DimensionVector(),
    "bleu": DimensionVector(),
    "f1": DimensionVector(),
    "auc": DimensionVector(),
    # Length (L)
    "m": DimensionVector(length=1),
    "km": DimensionVector(length=1),
    "cm": DimensionVector(length=1),
    "mm": DimensionVector(length=1),
    "um": DimensionVector(length=1),
    "μm": DimensionVector(length=1),
    "nm": DimensionVector(length=1),
    "pm": DimensionVector(length=1),
    # Mass (M)
    "kg": DimensionVector(mass=1),
    "g": DimensionVector(mass=1),
    "mg": DimensionVector(mass=1),
    "ug": DimensionVector(mass=1),
    "μg": DimensionVector(mass=1),
    # Time (T)
    "s": DimensionVector(time=1),
    "sec": DimensionVector(time=1),
    "ms": DimensionVector(time=1),
    "us": DimensionVector(time=1),
    "μs": DimensionVector(time=1),
    "ns": DimensionVector(time=1),
    "min": DimensionVector(time=1),
    "h": DimensionVector(time=1),
    "hr": DimensionVector(time=1),
    "day": DimensionVector(time=1),
    "yr": DimensionVector(time=1),
    # Current, Temperature, Amount
    "a": DimensionVector(current=1),
    "ma": DimensionVector(current=1),
    "k": DimensionVector(temperature=1),
    "c": DimensionVector(temperature=1),
    "degc": DimensionVector(temperature=1),
    "°c": DimensionVector(temperature=1),
    "mol": DimensionVector(amount=1),
    "mmol": DimensionVector(amount=1),
    "umol": DimensionVector(amount=1),
    # Volume & concentration
    "l": DimensionVector(length=3),
    "ml": DimensionVector(length=3),
    "ul": DimensionVector(length=3),
    "molar": DimensionVector(amount=1, length=-3),
    # Derived physics / engineering
    "hz": DimensionVector(time=-1),
    "khz": DimensionVector(time=-1),
    "mhz": DimensionVector(time=-1),
    "ghz": DimensionVector(time=-1),
    "n": DimensionVector(mass=1, length=1, time=-2),
    "j": DimensionVector(mass=1, length=2, time=-2),
    "kj": DimensionVector(mass=1, length=2, time=-2),
    "w": DimensionVector(mass=1, length=2, time=-3),
    "kw": DimensionVector(mass=1, length=2, time=-3),
    "pa": DimensionVector(mass=1, length=-1, time=-2),
    "kpa": DimensionVector(mass=1, length=-1, time=-2),
    "v": DimensionVector(mass=1, length=2, time=-3, current=-1),
    "mv": DimensionVector(mass=1, length=2, time=-3, current=-1),
    "ohm": DimensionVector(mass=1, length=2, time=-3, current=-2),
    # Information / CS / AI
    "bit": DimensionVector(info=1),
    "bits": DimensionVector(info=1),
    "b": DimensionVector(info=1),
    "byte": DimensionVector(info=1),
    "bytes": DimensionVector(info=1),
    "kb": DimensionVector(info=1),
    "mb": DimensionVector(info=1),
    "gb": DimensionVector(info=1),
    "tb": DimensionVector(info=1),
    "token": DimensionVector(info=1),
    "tokens": DimensionVector(info=1),
    "flop": DimensionVector(count=1),
    "flops": DimensionVector(count=1),
    "gflop": DimensionVector(count=1),
    "tflop": DimensionVector(count=1),
    # Economics & discrete counts
    "usd": DimensionVector(currency=1),
    "cny": DimensionVector(currency=1),
    "eur": DimensionVector(currency=1),
    "$": DimensionVector(currency=1),
    "count": DimensionVector(count=1),
    "samples": DimensionVector(count=1),
    "cells": DimensionVector(count=1),
    "vehicles": DimensionVector(count=1),
    "veh": DimensionVector(count=1),
    "requests": DimensionVector(count=1),
    "req": DimensionVector(count=1),
}


def parse_unit_to_dimension(unit_str: Optional[str]) -> Optional[DimensionVector]:
    """Parse simple or compound scientific unit string (e.g. 'GB/s', 'm/s^2', 'mg/L', 'tokens/s') into DimensionVector."""
    if unit_str is None:
        return DimensionVector()
    raw = unit_str.strip()
    if not raw or raw in ("1", "dimensionless", "unitless"):
        return DimensionVector()
    # Special case uppercase 'M' = Molar (mol/L) vs lowercase 'm' = meter
    if raw in ("M", "mM", "uM", "μM", "nM"):
        return DimensionVector(amount=1, length=-3)
    if raw.lower() in _ATOMIC_UNITS:
        return _ATOMIC_UNITS[raw.lower()]

    # Handle compound division "num / den" and multiplication "*" or "·"
    parts = [p.strip() for p in raw.split("/")]
    if len(parts) > 2:
        return None

    def _parse_product(expr: str) -> Optional[DimensionVector]:
        acc = DimensionVector()
        tokens = [t.strip() for t in re.split(r"[\s*·]+", expr) if t.strip()]
        if not tokens:
            return acc
        for tok in tokens:
            m = re.fullmatch(r"([A-Za-z%$°μ]+)(?:\^?(-?\d+(?:\.\d+)?))?", tok)
            if not m:
                return None
            base_str = m.group(1)
            exp = float(m.group(2)) if m.group(2) is not None else 1.0
            if base_str in ("M", "mM", "uM", "μM", "nM"):
                base_dim = DimensionVector(amount=1, length=-3)
            else:
                base_dim = _ATOMIC_UNITS.get(base_str.lower())
            if base_dim is None:
                return None
            acc = acc.mul(base_dim.power(exp))
        return acc

    num_dim = _parse_product(parts[0])
    if num_dim is None:
        return None
    if len(parts) == 2:
        den_dim = _parse_product(parts[1])
        if den_dim is None:
            return None
        return num_dim.div(den_dim)
    return num_dim


@dataclass(frozen=True)
class DimensionalCheckResult:
    ok: bool
    result_dimension: Optional[DimensionVector]
    errors: List[str]
    referenced_identifiers: List[str]


_DIMENSIONLESS_FUNCS = frozenset({"exp", "log", "ln", "sin", "cos", "tan", "tanh", "sigmoid"})
_PRESERVING_FUNCS = frozenset({"abs", "min", "max", "sum", "mean", "avg"})


def check_formula_dimensions(
    formula_expr: str,
    symbol_dimensions: Dict[str, DimensionVector],
    allow_assignment_or_comparison: bool = True,
) -> DimensionalCheckResult:
    """Parse a formula or constraint AST and verify symbol registration + dimensional homogeneity."""
    expr = formula_expr.strip()
    if not expr:
        return DimensionalCheckResult(ok=True, result_dimension=None, errors=[], referenced_identifiers=[])

    # Normalize single '=' assignment into '==' comparison for AST checking
    normalized = re.sub(r"(?<![<>=!])=(?!=)", "==", expr) if allow_assignment_or_comparison else expr
    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError as exc:
        return DimensionalCheckResult(
            ok=False,
            result_dimension=None,
            errors=[f"Formula syntax error in '{formula_expr}': {exc.msg}"],
            referenced_identifiers=[],
        )

    errors: List[str] = []
    referenced: List[str] = []

    def _infer(node: ast.AST) -> Optional[DimensionVector]:
        if isinstance(node, ast.Expression):
            return _infer(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return DimensionVector()  # Numeric constant treated as dimensionless scalar
        if isinstance(node, ast.Name):
            referenced.append(node.id)
            if node.id not in symbol_dimensions:
                errors.append(f"Undeclared symbol '{node.id}' in expression '{formula_expr}'")
                return None
            return symbol_dimensions[node.id]
        if isinstance(node, ast.UnaryOp):
            return _infer(node.operand)
        if isinstance(node, ast.BinOp):
            ld = _infer(node.left)
            rd = _infer(node.right)
            if ld is None or rd is None:
                return None
            if isinstance(node.op, (ast.Add, ast.Sub)):
                # Allow constant 0 to compare/add with any dimension cleanly
                left_is_zero = isinstance(node.left, ast.Constant) and node.left.value == 0
                right_is_zero = isinstance(node.right, ast.Constant) and node.right.value == 0
                if not left_is_zero and not right_is_zero and not ld.equals(rd):
                    errors.append(
                        f"Dimensional mismatch in addition/subtraction: [{ld.short_label()}] vs [{rd.short_label()}] in '{formula_expr}'"
                    )
                    return None
                return rd if left_is_zero else ld
            if isinstance(node.op, ast.Mult):
                return ld.mul(rd)
            if isinstance(node.op, ast.Div):
                return ld.div(rd)
            if isinstance(node.op, ast.Pow):
                if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                    return ld.power(float(node.right.value))
                if not rd.is_dimensionless():
                    errors.append(f"Exponent must be dimensionless, got [{rd.short_label()}] in '{formula_expr}'")
                    return None
                return DimensionVector()
        if isinstance(node, ast.Compare):
            left_dim = _infer(node.left)
            prev_node = node.left
            for comp in node.comparators:
                right_dim = _infer(comp)
                if left_dim is not None and right_dim is not None:
                    left_is_const = isinstance(prev_node, ast.Constant)
                    right_is_const = isinstance(comp, ast.Constant)
                    # Only enforce dimension equality when comparing two non-constant quantities
                    # (comparing a quantity to a numeric threshold like latency <= 50 is allowed)
                    if not left_is_const and not right_is_const and not left_dim.equals(right_dim):
                        errors.append(
                            f"Dimensional mismatch in comparison: [{left_dim.short_label()}] vs [{right_dim.short_label()}] in '{formula_expr}'"
                        )
                left_dim = right_dim
                prev_node = comp
            return DimensionVector()
        if isinstance(node, ast.BoolOp):
            for val in node.values:
                _infer(val)
            return DimensionVector()
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id.lower()
            arg_dims = [_infer(a) for a in node.args]
            if fname == "sqrt" and len(arg_dims) == 1 and arg_dims[0] is not None:
                return arg_dims[0].power(0.5)
            if fname in _DIMENSIONLESS_FUNCS:
                for ad in arg_dims:
                    if ad is not None and not ad.is_dimensionless():
                        errors.append(
                            f"Function '{fname}' requires dimensionless argument, got [{ad.short_label()}] in '{formula_expr}'"
                        )
                return DimensionVector()
            if fname in _PRESERVING_FUNCS:
                valid = [d for d in arg_dims if d is not None]
                if len(valid) >= 2 and any(not valid[0].equals(d) for d in valid[1:]):
                    errors.append(f"Mismatched argument dimensions in '{fname}(...)' in '{formula_expr}'")
                return valid[0] if valid else DimensionVector()
            return DimensionVector()
        return DimensionVector()

    res_dim = _infer(tree)
    return DimensionalCheckResult(
        ok=(len(errors) == 0),
        result_dimension=res_dim,
        errors=errors,
        referenced_identifiers=list(dict.fromkeys(referenced)),
    )
