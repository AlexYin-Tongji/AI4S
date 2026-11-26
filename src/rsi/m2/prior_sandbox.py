"""Network-free, data-free AST & Subprocess Sandbox for M2 Prior Predictive Self-Check."""

from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import sys
from typing import List, Optional, Tuple

from rsi.anchor.camel_guard import CaMeLGuard
from rsi.anchor.ledger import canonical_hash
from rsi.m2.schemas import SandboxCheckResult
from rsi.types import ActionKind, CallerContext, ResourceKind

ALLOWED_IMPORT_ROOTS = frozenset({"math", "numpy", "scipy"})
FORBIDDEN_CALL_NAMES = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "__import__",
        "input",
        "breakpoint",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "memoryview",
    }
)
FORBIDDEN_ATTR_PREFIXES = ("__",)

# Pure synthetic probe design matrix (J=3 alternatives x K=4 standardized attributes)
# Never contains any real user or experimental data!
DEFAULT_SYNTHETIC_PROBE_DESIGN: List[List[float]] = [
    [-0.9, 1.0, 0.7, 0.2],   # Option A: higher cost, very fast power, high availability, moderate reliability
    [0.8, -0.6, -0.3, 0.1],  # Option B: low cost, slower power, lower availability
    [0.1, 0.2, 0.4, 0.9],    # Option C: balanced cost/power, high reliability
]


def audit_model_ast(code: str) -> Tuple[bool, str]:
    """Static AST security audit allowing only pure math/numpy/scipy forward models."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError at line {exc.lineno}: {exc.msg}"

    has_entry_fn = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "sample_prior_predictive":
            has_entry_fn = True

        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORT_ROOTS:
                    return False, f"Disallowed import '{alias.name}' (whitelist: math, numpy, scipy)"

        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".")[0]
            if root not in ALLOWED_IMPORT_ROOTS:
                return False, f"Disallowed import from '{mod}' (whitelist: math, numpy, scipy)"

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALL_NAMES:
                return False, f"Disallowed builtin call '{node.func.id}()'"
            if isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_CALL_NAMES:
                return False, f"Disallowed attribute call '.{node.func.attr}()'"

        elif isinstance(node, ast.Attribute):
            if any(node.attr.startswith(p) for p in FORBIDDEN_ATTR_PREFIXES):
                return False, f"Disallowed dunder attribute access '.{node.attr}'"

        elif isinstance(node, ast.Name):
            if node.id.startswith("__") and node.id not in ("__name__",):
                return False, f"Disallowed dunder identifier '{node.id}'"

    if not has_entry_fn:
        return False, "Missing required entry function 'def sample_prior_predictive(probe_design, n_samples=200, seed=42)'"

    return True, "AST security audit passed"


_SANDBOX_RUNNER_SCRIPT = r"""
import json, sys, math
payload = json.loads(sys.stdin.read())
code = payload["code"]
probe = payload["probe"]
n_samples = int(payload["n_samples"])
seed = int(payload["seed"])

safe_builtins = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "float": float, "int": int, "len": len,
    "list": list, "max": max, "min": min, "pow": pow, "range": range,
    "round": round, "set": set, "sorted": sorted, "str": str, "sum": sum,
    "tuple": tuple, "zip": zip, "Exception": Exception, "ValueError": ValueError,
    "__import__": __import__,
}
ns = {"__builtins__": safe_builtins, "__name__": "__sandbox__"}
exec(compile(code, "<m2_model>", "exec"), ns, ns)
fn = ns["sample_prior_predictive"]
res = fn(probe, n_samples=n_samples, seed=seed)
probs = [float(x) for x in res]
print(json.dumps({"probs": probs}))
"""


class PriorSyntaxSandbox:
    """Executes M2 candidate forward models in an isolated subprocess with zero data vault access."""

    def __init__(self, timeout_seconds: float = 5.0) -> None:
        self.timeout_seconds = timeout_seconds

    def check_model(
        self,
        ctx: CallerContext,
        hid: str,
        code: str,
        probe_design: Optional[List[List[float]]] = None,
        n_samples: int = 200,
        seed: int = 42,
    ) -> SandboxCheckResult:
        CaMeLGuard.assert_allowed(ctx, ResourceKind.CODE_EXECUTION, ActionKind.EXECUTE_SANDBOX)
        probe = probe_design or DEFAULT_SYNTHETIC_PROBE_DESIGN
        prog_hash = canonical_hash({"hid": hid, "code": code.strip()})

        ast_ok, ast_msg = audit_model_ast(code)
        if not ast_ok:
            return SandboxCheckResult(
                hid=hid,
                passed=False,
                ast_ok=False,
                runtime_ok=False,
                error=f"ASTSecurityViolation: {ast_msg}",
                program_sha256=prog_hash,
            )

        # Minimal isolated environment (no API keys, no project paths)
        minimal_env = {
            k: v
            for k, v in os.environ.items()
            if k.upper() in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "WINDIR", "OMP_NUM_THREADS")
        }
        minimal_env["PYTHONNOUSERSITE"] = "1"

        stdin_payload = json.dumps(
            {"code": code, "probe": probe, "n_samples": n_samples, "seed": seed}
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _SANDBOX_RUNNER_SCRIPT],
                input=stdin_payload,
                text=True,
                capture_output=True,
                timeout=self.timeout_seconds,
                env=minimal_env,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return SandboxCheckResult(
                hid=hid,
                passed=False,
                ast_ok=True,
                runtime_ok=False,
                error=f"SandboxTimeoutError: exceeded {self.timeout_seconds}s",
                program_sha256=prog_hash,
            )

        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "Unknown runtime error").strip()[-400:]
            return SandboxCheckResult(
                hid=hid,
                passed=False,
                ast_ok=True,
                runtime_ok=False,
                error=f"SandboxRuntimeError: {err_tail}",
                program_sha256=prog_hash,
            )

        try:
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            parsed = json.loads(lines[-1])
            probs = [float(x) for x in parsed["probs"]]
        except Exception as exc:
            return SandboxCheckResult(
                hid=hid,
                passed=False,
                ast_ok=True,
                runtime_ok=False,
                error=f"Invalid sandbox output: {exc}",
                program_sha256=prog_hash,
            )

        if len(probs) != len(probe):
            return SandboxCheckResult(
                hid=hid,
                passed=False,
                ast_ok=True,
                runtime_ok=False,
                error=f"Expected probability vector of length {len(probe)}, got {len(probs)}",
                program_sha256=prog_hash,
            )
        if any(math.isnan(p) or math.isinf(p) or p < -1e-6 for p in probs):
            return SandboxCheckResult(
                hid=hid,
                passed=False,
                ast_ok=True,
                runtime_ok=False,
                error=f"Invalid probability values (NaN/Inf/negative): {probs}",
                program_sha256=prog_hash,
            )
        total = sum(probs)
        if abs(total - 1.0) > 1e-3:
            return SandboxCheckResult(
                hid=hid,
                passed=False,
                ast_ok=True,
                runtime_ok=False,
                error=f"Probe predictive distribution must sum to 1.0, got {total:.6f}",
                program_sha256=prog_hash,
            )

        normalized = [round(max(0.0, p) / total, 6) for p in probs]
        return SandboxCheckResult(
            hid=hid,
            passed=True,
            ast_ok=True,
            runtime_ok=True,
            probe_predictive_dist=normalized,
            program_sha256=prog_hash,
        )
