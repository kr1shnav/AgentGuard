"""Spans, metrics, and diagnostics derived from recorded runs."""

from agentguard.observability.failures import Failure, FailureReport, diagnose
from agentguard.observability.metrics import (
    ModelMetrics,
    OperationMetrics,
    RunMetrics,
    TimeStats,
    TokenTotals,
    ToolMetrics,
    compute_metrics,
)
from agentguard.observability.trace import (
    Duration,
    DurationSource,
    ErrorInfo,
    IssueCode,
    ModelInfo,
    RunTrace,
    Span,
    SpanKind,
    SpanStatus,
    TraceBuilder,
    TraceIssue,
    build_trace,
)
from agentguard.observability.usage import TokenUsage

__all__ = [
    "Duration",
    "DurationSource",
    "ErrorInfo",
    "Failure",
    "FailureReport",
    "IssueCode",
    "ModelInfo",
    "ModelMetrics",
    "OperationMetrics",
    "RunMetrics",
    "RunTrace",
    "Span",
    "SpanKind",
    "SpanStatus",
    "TimeStats",
    "TokenTotals",
    "TokenUsage",
    "ToolMetrics",
    "TraceBuilder",
    "TraceIssue",
    "build_trace",
    "compute_metrics",
    "diagnose",
]
