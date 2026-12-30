"""Regression detector: baseline vs current reconstruction metrics."""

from __future__ import annotations

from engine.multiengine.regression_detector import RegressionReport, detect_regression


def _baseline() -> dict[str, float]:
    return {
        "registration_ratio": 1.0,
        "points_total": 1000.0,
        "rmse": 0.05,
    }


def test_regression_detected_when_current_worse_than_baseline():
    baseline = _baseline()
    current = {
        "registration_ratio": 0.85,   # 15% drop (>10%) -> regression
        "points_total": 800.0,        # 20% drop -> regression
        "rmse": 0.08,                 # 60% increase for a "lower is better" metric -> regression
    }
    report = detect_regression(baseline, current)
    assert report.regression is True
    assert report.reason is None
    assert report.severity in ("moderate", "severe", "critical")
    assert len(report.regressions_detected) == 3
    assert report.metric_changes["registration_ratio"].is_regression is True
    assert report.metric_changes["points_total"].is_regression is True
    assert report.metric_changes["rmse"].is_regression is True
    assert len(report.recommendations) >= 3


def test_no_regression_when_current_better_than_baseline():
    baseline = _baseline()
    current = {
        "registration_ratio": 1.0,    # unchanged
        "points_total": 1100.0,       # 10% gain (higher is better) -> not a regression
        "rmse": 0.04,                 # 20% drop for "lower is better" -> not a regression
    }
    report = detect_regression(baseline, current)
    assert report.regression is False
    assert report.reason is None
    assert report.severity == "none"
    assert len(report.regressions_detected) == 0


def test_no_baseline_means_regression_none():
    report = detect_regression(None, {"registration_ratio": 0.9})
    assert report.regression is None
    assert report.reason == "no_baseline"
    assert report.severity == "none"
    assert report.metric_changes == {}
    assert report.regressions_detected == []

    report = detect_regression({}, {"registration_ratio": 0.9})
    assert report.regression is None
    assert report.reason == "no_baseline"


def test_metric_absent_in_current_is_not_fabricated():
    baseline = {"registration_ratio": 1.0, "points_total": 1000.0}
    current = {"registration_ratio": 0.9}  # points_total missing
    report = detect_regression(baseline, current)
    assert report.regression is False
    assert report.metric_changes["points_total"].current is None
    assert report.metric_changes["points_total"].change_percent is None
    assert "points_total" in report.recommendations[0]


def test_malformed_input_raises_value_error():
    for bad in ("not a dict", [1, 2], 5):
        try:
            detect_regression(bad, {})
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for baseline {bad!r}")

    try:
        detect_regression({"a": 1.0}, {"a": "not a number"})
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for non-numeric current metric")


def test_zero_baseline_is_reported_honestly():
    baseline = {"registration_ratio": 0.0}
    current = {"registration_ratio": 0.9}
    report = detect_regression(baseline, current)
    assert report.regression is False
    assert report.metric_changes["registration_ratio"].change_percent is None
    assert any("zero baseline" in r for r in report.recommendations)


def test_report_is_frozen_dataclass():
    report = detect_regression(_baseline(), _baseline())
    assert isinstance(report, RegressionReport)
    assert report.regression is False

