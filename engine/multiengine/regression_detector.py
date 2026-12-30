"""Regression detection for reconstruction metrics.

Compares a baseline metrics snapshot against a current snapshot and reports
any metric that degraded by more than 10%. Direction is per-metric: "higher
is better" metrics (registration ratio, point/entity counts, coverage)
regress when they fall; "lower is better" metrics (error, rmse, runtime,
latency) regress when they rise.

Missing a baseline is reported honestly: ``regression`` is ``None`` with
``reason == "no_baseline"``. Nothing is fabricated and no metric is ever
silently ignored.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

#: Metric name substrings treated as "lower is better". Everything else
#: defaults to "higher is better".
_LOWER_IS_BETTER = ("error", "rmse", "mae", "mse", "runtime", "latency",
                    "seconds", "ms", "duration", "cost")

_REGRESSION_THRESHOLD = 0.10  # a metric must degrade by more than 10%


def _direction(name: str) -> str:
    lowered = str(name).lower()
    return "lower" if any(tok in lowered for tok in _LOWER_IS_BETTER) else "higher"


@dataclass(frozen=True)
class MetricChange:
    """The measured change for one metric between baseline and current."""

    name: str
    baseline: Optional[float]
    current: Optional[float]
    change_percent: Optional[float]
    is_regression: bool
    direction: str


@dataclass(frozen=True)
class RegressionReport:
    """Outcome of comparing baseline against current reconstruction metrics.

    ``regression`` is None when no baseline exists (reason "no_baseline"),
    otherwise True when at least one metric degraded by more than 10%.
    """

    metric_changes: dict[str, MetricChange]
    regressions_detected: list[MetricChange]
    severity: str
    recommendations: list[str]
    regression: Optional[bool] = None
    reason: Optional[str] = None


def _no_baseline_report() -> RegressionReport:
    return RegressionReport(
        metric_changes={},
        regressions_detected=[],
        severity="none",
        recommendations=["no baseline metrics available -- cannot detect regression"],
        regression=None,
        reason="no_baseline",
    )


def _severity(max_degradation: Optional[float]) -> str:
    if max_degradation is None:
        return "none"
    d = abs(max_degradation)
    if d <= _REGRESSION_THRESHOLD:
        return "none"
    if d <= 0.20:
        return "minor"
    if d <= 0.40:
        return "moderate"
    if d <= 0.60:
        return "severe"
    return "critical"


def _to_dict(report: RegressionReport) -> dict:
    return {
        "regression": report.regression,
        "reason": report.reason,
        "severity": report.severity,
        "regressions_detected": [
            {
                "name": m.name,
                "baseline": m.baseline,
                "current": m.current,
                "change_percent": m.change_percent,
                "direction": m.direction,
            }
            for m in report.regressions_detected
        ],
        "recommendations": list(report.recommendations),
        "metric_changes": {
            name: {
                "baseline": m.baseline,
                "current": m.current,
                "change_percent": m.change_percent,
                "is_regression": m.is_regression,
                "direction": m.direction,
            }
            for name, m in report.metric_changes.items()
        },
    }


def detect_regression(baseline_metrics, current_metrics) -> RegressionReport:
    """Compare ``baseline_metrics`` against ``current_metrics``.

    Parameters
    ----------
    baseline_metrics:
        Mapping of metric name -> baseline value. ``None`` or empty means no
        baseline is available.
    current_metrics:
        Mapping of metric name -> current value.

    Returns
    -------
    RegressionReport
        With ``regression=None`` and ``reason="no_baseline"`` when there is
        no baseline. Malformed input raises ValueError.
    """
    if baseline_metrics is None:
        return _no_baseline_report()
    if not isinstance(baseline_metrics, dict):
        raise ValueError("baseline_metrics must be a mapping of metric name to value")
    if len(baseline_metrics) == 0:
        return _no_baseline_report()

    if not isinstance(current_metrics, dict):
        raise ValueError("current_metrics must be a mapping of metric name to value")

    changes: dict[str, MetricChange] = {}
    regressions: list[MetricChange] = []
    recommendations: list[str] = []

    for name, baseline in baseline_metrics.items():
        name = str(name)
        if isinstance(baseline, bool) or not isinstance(baseline, (int, float)):
            raise ValueError(
                f"baseline metric {name!r} must be a real number, "
                f"got {type(baseline).__name__}"
            )
        baseline = float(baseline)

        current = current_metrics.get(name)
        if current is None:
            changes[name] = MetricChange(
                name=name, baseline=baseline, current=None,
                change_percent=None, is_regression=False, direction=_direction(name),
            )
            recommendations.append(
                f"metric {name!r} present in baseline but missing in current metrics"
            )
            continue
        if isinstance(current, bool) or not isinstance(current, (int, float)):
            raise ValueError(
                f"current metric {name!r} must be a real number, "
                f"got {type(current).__name__}"
            )
        current = float(current)

        direction = _direction(name)
        if abs(baseline) < 1e-12:
            # A zero baseline makes a percentage change undefined: report it
            # honestly instead of inventing a degradation figure.
            changes[name] = MetricChange(
                name=name, baseline=baseline, current=current,
                change_percent=None, is_regression=False, direction=direction,
            )
            recommendations.append(
                f"metric {name!r} has a zero baseline -- percentage change undefined"
            )
            continue

        if direction == "higher":
            change_percent = (current - baseline) / abs(baseline) * 100.0
        else:
            change_percent = (baseline - current) / abs(baseline) * 100.0

        is_regression = change_percent < -_REGRESSION_THRESHOLD * 100.0
        changes[name] = MetricChange(
            name=name, baseline=baseline, current=current,
            change_percent=round(change_percent, 4), is_regression=is_regression,
            direction=direction,
        )
        if is_regression:
            regressions.append(changes[name])
            recommendations.append(
                f"metric {name!r} regressed {abs(change_percent):.1f}% "
                f"({baseline} -> {current}, {direction} is better)"
            )

    max_degradation = None
    if regressions:
        max_degradation = min(m.change_percent for m in regressions)  # most negative

    severity = _severity(max_degradation)
    if not regressions:
        recommendations.append("no metric regressions detected vs baseline")

    return RegressionReport(
        metric_changes=changes,
        regressions_detected=regressions,
        severity=severity,
        recommendations=recommendations,
        regression=len(regressions) > 0,
        reason=None,
    )


__all__ = [
    "MetricChange",
    "RegressionReport",
    "detect_regression",
    "_to_dict",
]
