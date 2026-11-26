"""Module 4 (M4): Isolated Multi-Channel Empirical Execution & Host-Signed Telemetry."""

from rsi.m4.adapters import (
    CodeSimSandboxAdapter,
    EmpiricalChannelAdapter,
    OfflineDataQueryAdapter,
    SurveyDCEDispatchAdapter,
)
from rsi.m4.pipeline import (
    M4IsolatedExecutionPipeline,
    MissingProtocolError,
    TelemetryStore,
    compute_host_telemetry_signature,
)
from rsi.m4.schemas import (
    GuardCheckOutcome,
    M4RunRequest,
    RIEstimateItem,
    SignedEmpiricalTelemetry,
)

__all__ = [
    "CodeSimSandboxAdapter",
    "EmpiricalChannelAdapter",
    "GuardCheckOutcome",
    "M4IsolatedExecutionPipeline",
    "M4RunRequest",
    "MissingProtocolError",
    "OfflineDataQueryAdapter",
    "RIEstimateItem",
    "SignedEmpiricalTelemetry",
    "SurveyDCEDispatchAdapter",
    "TelemetryStore",
    "compute_host_telemetry_signature",
]
