"""Shared enums, value types, and caller context across all RSI modules."""

from __future__ import annotations

from enum import Enum
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class ResearchParadigm(str, Enum):
    EXPERIMENTAL_CAUSAL = "EXPERIMENTAL_CAUSAL"
    OBSERVATIONAL_ATTRIBUTION = "OBSERVATIONAL_ATTRIBUTION"
    QUASI_EXPERIMENTAL = "QUASI_EXPERIMENTAL"
    HYBRID_EMPIRICAL = "HYBRID_EMPIRICAL"


class ModuleRole(str, Enum):
    M0 = "M0"
    M1 = "M1"
    M2 = "M2"
    M3 = "M3"
    M4 = "M4"
    M5 = "M5"
    M6 = "M6"
    ANCHOR = "ANCHOR"


class ResourceKind(str, Enum):
    T0_HARDCORE = "T0_HARDCORE"
    T1_CAUSAL_GRAPH = "T1_CAUSAL_GRAPH"
    T2_LEDGER = "T2_LEDGER"
    T3_COLD_POOL = "T3_COLD_POOL"
    EXTERNAL_SEARCH = "EXTERNAL_SEARCH"
    CODE_EXECUTION = "CODE_EXECUTION"
    EVOLVE_BLOCK = "EVOLVE_BLOCK"
    DATA_VAULT = "DATA_VAULT"


class ActionKind(str, Enum):
    READ = "READ"
    READ_RESTRICTED = "READ_RESTRICTED"
    WRITE_DRAFT = "WRITE_DRAFT"
    WRITE_SKELETON = "WRITE_SKELETON"
    WRITE_APPEND = "WRITE_APPEND"
    WRITE_ACE_ATOMIC = "WRITE_ACE_ATOMIC"
    WRITE_QUARANTINED = "WRITE_QUARANTINED"
    LOCK = "LOCK"
    EXECUTE_SEARCH = "EXECUTE_SEARCH"
    EXECUTE_SANDBOX = "EXECUTE_SANDBOX"
    WRITE_EVOLVE = "WRITE_EVOLVE"
    MOUNT_PRIVATE_DATA = "MOUNT_PRIVATE_DATA"


class HardCoreStatus(str, Enum):
    DRAFT_PENDING_HUMAN = "DRAFT_PENDING_HUMAN"
    LOCKED = "LOCKED"
    DEPRECATED = "DEPRECATED"


class VariableRole(str, Enum):
    CONTROLLABLE = "controllable"
    OBSERVABLE = "observable"
    LATENT_MODERATOR = "latent_moderator"
    OUTCOME = "outcome"


class CausalAtomicState(str, Enum):
    """5 mutually exclusive local causal states S_uv."""

    U_TO_V = "u->v"
    V_TO_U = "v->u"
    BIDIRECTED_CONFOUNDED = "u<->v"
    CAUSAL_AND_CONFOUNDED = "u<=>_conf_v"
    NONE = "none"


class PAGEndpoint(str, Enum):
    """Projected Partial Ancestral Graph edge representation."""

    NONE = "none"
    DIRECTED_UV = "->"
    DIRECTED_VU = "<-"
    BIDIRECTED = "<->"
    PARTIAL_UV = "o->"
    PARTIAL_VU = "<-o"
    CIRCLE = "o-o"


class EvidenceGrade(str, Enum):
    SYSTEMATIC_REVIEW_RCT_DCE = "SYSTEMATIC_REVIEW_RCT_DCE"
    LARGE_OBSERVATIONAL_ECONOMETRIC = "LARGE_OBSERVATIONAL_ECONOMETRIC"
    SURVEY_INDUSTRY_REPORT = "SURVEY_INDUSTRY_REPORT"
    MEDIA_OPINION = "MEDIA_OPINION"


class EvidenceScope(str, Enum):
    """Explicit epistemic boundary separating literature priors, in-silico simulation, and real-world observations."""

    LITERATURE_ONLY = "LITERATURE_ONLY"
    IN_SILICO = "IN_SILICO"
    EMPIRICAL = "EMPIRICAL"


class VerificationStatus(str, Enum):
    VERIFIED = "VERIFIED"
    FORMAT_VALID_UNCHECKED = "FORMAT_VALID_UNCHECKED"
    FAILED = "FAILED"


class HAGDecision(str, Enum):
    APPROVE = "APPROVE"
    REVISE = "REVISE"
    STOP = "STOP"


class HypothesisRole(str, Enum):
    NULL_BASELINE = "NULL_BASELINE"
    COMPETING_MECHANISM = "COMPETING_MECHANISM"


class VerdictCode(str, Enum):
    CONVERGED_SUPPORT = "1_CONVERGED_SUPPORT"
    CONVERGED_FALSIFIED = "-1_CONVERGED_FALSIFIED"
    INCONCLUSIVE_CONTINUE = "0_INCONCLUSIVE_CONTINUE"
    PARADIGM_ANOMALY = "2_PARADIGM_ANOMALY"
    BUDGET_EXHAUSTED_PARTIAL = "3_BUDGET_EXHAUSTED_PARTIAL"


class SearchLLMPreset(str, Enum):
    DEEPSEEK_TOOLS = "deepseek_tools"
    DASHSCOPE_ENABLE_SEARCH = "dashscope_enable_search"
    OPENAI_WEB_SEARCH = "openai_web_search"
    CUSTOM = "custom"


class CallerContext(BaseModel):
    """Security context passed into CaMeL-guarded resources."""

    role: ModuleRole
    session_id: str = Field(default_factory=lambda: f"sess_{uuid4().hex[:12]}")
    trace_id: str = Field(default_factory=lambda: f"tr_{uuid4().hex[:12]}")
    hag_approval_token: Optional[str] = None
