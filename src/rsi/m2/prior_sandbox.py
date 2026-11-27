"""Network-free, data-free AST & Subprocess Sandbox for M2 Prior Predictive Self-Check."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

from rsi.anchor.camel_guard import CaMeLGuard
from rsi.anchor.ledger import canonical_hash
from rsi.anchor.probe_response import ProbeResponseMode
from rsi.kb.models import CompetingHypothesis
from rsi.m2.schemas import SandboxCheckResult
from rsi.types import ActionKind, CallerContext, ResourceKind

NUMERIC_IMPORTS = frozenset({"math", "numpy", "numpy.random", "numpy.linalg",
                             "scipy", "scipy.special", "scipy.stats"})
# Do not grant a generated program all public I/O, memory or reflection APIs
# merely because a numerical package exposes them alongside its mathematics.
NUMERIC_NAMES = frozenset("""
    numpy math scipy random linalg special stats
    array asarray zeros ones empty full zeros_like ones_like eye arange linspace
    abs absolute add all allclose any argmax argmin argsort average clip concatenate
    count_nonzero cumsum diag diff divide dot einsum exp expit expm1 floor
    isclose isfinite isinf isnan log log1p log2 logsumexp max maximum mean median
    min minimum nansum nanmean percentile power prod quantile repeat reshape
    sign sin cos sort sqrt square stack std subtract sum tanh transpose var where
    default_rng normal uniform integers choice binomial beta gamma dirichlet
    multivariate_normal multinomial standard_normal permutation
    inv solve det norm softmax erf erfc gammaln logistic norm cdf pdf ppf
    e pi inf nan float32 float64 int32 int64 ndarray shape ndim size T flatten ravel
    astype tolist item copy append extend get items keys values pop index count
    acos asin atan atan2 ceil copysign cosh degrees exp2 fabs factorial fmod
    frexp fsum hypot isqrt ldexp lgamma log10 radians remainder sinh tan trunc
""".split())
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

# Pure synthetic probe design matrix (J=3 alternatives x K=4 standardized attributes)
# Never contains any real user or experimental data!
DEFAULT_SYNTHETIC_PROBE_DESIGN: List[List[float]] = [
    [-0.9, 1.0, 0.7, 0.2],   # Option A: higher cost, very fast power, high availability, moderate reliability
    [0.8, -0.6, -0.3, 0.1],  # Option B: low cost, slower power, lower availability
    [0.1, 0.2, 0.4, 0.9],    # Option C: balanced cost/power, high reliability
]


def read_preregistered_program(project_dir: Path, hypothesis: CompetingHypothesis) -> str:
    models_dir = (project_dir / "models").resolve()
    path = (project_dir / hypothesis.model_program_ref).resolve()
    if not path.is_relative_to(models_dir) or path.suffix != ".py":
        raise ValueError(f"{hypothesis.hid} 的模型文件不在项目模型目录内。")
    code = path.read_text(encoding="utf-8")
    digest = canonical_hash({"hid": hypothesis.hid, "code": code.strip()})
    if digest != hypothesis.program_sha256:
        raise ValueError(f"{hypothesis.hid} 的程序内容与 M2 预注册签名不符。")
    return code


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
                if alias.name not in NUMERIC_IMPORTS:
                    return False, f"Disallowed import '{alias.name}' (whitelist: math, numpy, scipy)"

        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if (node.level or mod not in NUMERIC_IMPORTS or
                    any(a.name not in NUMERIC_NAMES for a in node.names)):
                return False, f"Disallowed import from '{mod}' (whitelist: math, numpy, scipy)"

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALL_NAMES:
                return False, f"Disallowed builtin call '{node.func.id}()'"
            if isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_CALL_NAMES:
                return False, f"Disallowed attribute call '.{node.func.attr}()'"

        elif isinstance(node, ast.Attribute):
            if node.attr not in NUMERIC_NAMES:
                return False, f"Unsupported numerical attribute '.{node.attr}'"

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
probes = payload["probes"]
n_samples = int(payload["n_samples"])
seed = int(payload["seed"])

safe_builtins = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "float": float, "int": int, "isinstance": isinstance,
    "len": len, "list": list, "max": max, "min": min, "pow": pow, "range": range,
    "round": round, "set": set, "sorted": sorted, "str": str, "sum": sum,
    "tuple": tuple, "zip": zip, "Exception": Exception, "ValueError": ValueError,
    "TypeError": TypeError, "IndexError": IndexError, "KeyError": KeyError,
    "__import__": __import__,
}
ns = {"__builtins__": safe_builtins, "__name__": "__sandbox__"}
exec(compile(code, "<m2_model>", "exec"), ns, ns)
fn = ns["sample_prior_predictive"]
result = []
for index, probe in enumerate(probes):
    probs = [float(x) for x in fn(probe, n_samples=n_samples, seed=seed + index)]
    if len(probs) != len(probe) or any(not math.isfinite(p) or p < 0 or p > 1 for p in probs):
        raise ValueError("Invalid predictive vector length or probability")
    if payload["response_mode"] == "conditional_binary":
        if payload["verify_conditions"] and abs(sum(probs)-1.0) < 1e-8:
            # Repeating all conditions should double their expected total count. A true
            # categorical softmax still sums to one and halves each duplicated response.
            repeated = [float(x) for x in fn(probe+probe, n_samples=n_samples, seed=seed+index)]
            if (len(repeated) != 2*len(probe) or any(not math.isfinite(p) or not 0 <= p <= 1 for p in repeated)):
                raise ValueError("Conditional response must return one probability per condition.")
            if abs(sum(repeated)-1.0) < 1e-8 and all(
                abs(repeated[i]+repeated[i+len(probe)]-p)<1e-8 for i,p in enumerate(probs)
            ):
                raise ValueError("Duplicating conditions splits their event probability. Do not normalize across conditions.")
        result.append(probs)
        continue
    total = sum(probs)
    if abs(total - 1.0) > 0.001:
        raise ValueError("Predictive probabilities must sum to one")
    result.append([p / total for p in probs])
print(json.dumps(result, allow_nan=False))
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
        response_mode: ProbeResponseMode = "categorical",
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

        try:
            probs = self.predict_designs(ctx, code, [probe], n_samples, seed, response_mode, verify_conditions=True)[0]
        except (ValueError, OSError) as exc:
            return SandboxCheckResult(
                hid=hid, passed=False, ast_ok=True, runtime_ok=False,
                error=str(exc), program_sha256=prog_hash,
            )
        return SandboxCheckResult(
            hid=hid, passed=True, ast_ok=True, runtime_ok=True,
            probe_predictive_dist=probs if response_mode == "conditional_binary" else [round(p, 6) for p in probs],
            program_sha256=prog_hash,
        )

    def predict_designs(
        self, ctx: CallerContext, code: str, probes: list, n_samples: int, seed: int,
        response_mode: ProbeResponseMode = "categorical",
        *, verify_conditions: bool = False,
    ) -> List[List[float]]:
        """Evaluate a batch of design matrices in one isolated interpreter startup."""
        CaMeLGuard.assert_allowed(ctx, ResourceKind.CODE_EXECUTION, ActionKind.EXECUTE_SANDBOX)
        if response_mode not in ("categorical", "conditional_binary"):
            raise ValueError("未识别的探针输出空间。")
        accepted, reason = audit_model_ast(code)
        if not accepted:
            raise ValueError(f"ASTSecurityViolation: {reason}")
        minimal_env = {
            k: v
            for k, v in os.environ.items()
            if k.upper() in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "WINDIR", "OMP_NUM_THREADS")
        }
        minimal_env["PYTHONNOUSERSITE"] = "1"

        stdin_payload = json.dumps(
            {"code": code, "probes": probes, "n_samples": n_samples, "seed": seed,
             "response_mode": response_mode, "verify_conditions":verify_conditions}
        )
        try:
            with tempfile.TemporaryDirectory() as working_dir:
                proc = subprocess.run(
                    [sys.executable, "-I", "-X", "utf8", "-c", _SANDBOX_RUNNER_SCRIPT],
                    input=stdin_payload, encoding="utf-8", errors="replace", capture_output=True,
                    timeout=self.timeout_seconds, env=minimal_env, cwd=working_dir, check=False,
                )
        except subprocess.TimeoutExpired:
            raise ValueError(f"SandboxTimeoutError: exceeded {self.timeout_seconds}s") from None

        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "Unknown runtime error").strip()[-400:]
            raise ValueError(f"SandboxRuntimeError: {err_tail}")

        try:
            result = json.loads(proc.stdout)
        except ValueError as exc:
            raise ValueError(f"Invalid sandbox output: {exc}") from exc
        if not isinstance(result, list) or len(result) != len(probes):
            raise ValueError("Incomplete sandbox batch result")
        return result
