"""Unit tests for the offline analysis helpers in ``core/`` and ``utils/``.

These modules are pure Python/Pandas/Scipy helpers, so they can be tested
without a database, network access or an LLM API key.
"""

import numpy as np
import pandas as pd

from core.domain import DomainIntelligence
from core.evaluation import ModelEvaluation
from core.explain import ExplainableAI
from core.monitor import SystemMonitor
from core.pipeline import DataPipeline
from core.stats import StatisticalTests
from utils.security import decrypt_data, encrypt_data, generate_key


def test_retail_analysis_counts_peak_periods():
    df = pd.DataFrame({"sales": [10, 11, 12, 50, 13]})
    result = DomainIntelligence().analyze_retail(df)
    assert set(result) == {"insight", "action"}
    assert "1 high-performance" in result["insight"]


def test_finance_analysis_flags_high_volatility():
    df = pd.DataFrame({"price": [1, 100, 1, 100, 1, 100]})
    result = DomainIntelligence().analyze_finance(df)
    assert "High" in result["insight"]


def test_evaluate_regression_perfect_prediction():
    result = ModelEvaluation().evaluate_regression([1, 2, 3], [1, 2, 3])
    assert result["r2"] == 1.0
    assert result["mae"] == 0
    assert result["rmse"] == 0
    assert "High" in result["accuracy_status"]


def test_evaluate_regression_constant_target_is_safe():
    # ss_tot == 0 must not divide by zero.
    result = ModelEvaluation().evaluate_regression([5, 5, 5], [5, 5, 5])
    assert result["r2"] == 0


def test_cross_validation_returns_mean_and_std():
    result = ModelEvaluation().cross_validate(
        np.array([1, 2, 3, 4, 5]), np.array([2, 4, 6, 8, 10]), cv=2
    )
    assert set(result) >= {"mean_r2", "std_r2", "interpretation"}
    assert result["mean_r2"] == 1.0


def test_explain_drivers_orders_by_absolute_importance():
    text = ExplainableAI().explain_drivers(
        np.array([0.1, 5.0, -2.0]), ["small", "big", "medium"]
    )
    lines = text.splitlines()
    assert lines[0] == "💡 Key Drivers identified:"
    assert "big" in lines[1]


def test_why_this_prediction_mentions_growth():
    text = ExplainableAI().why_this_prediction(100, 150)
    assert "growth" in text
    assert "50" in text


def test_t_test_detects_clear_difference():
    result = StatisticalTests().t_test(
        [1, 2, 3, 4, 5], [100, 101, 102, 103, 104]
    )
    assert bool(result["significant"]) is True
    assert result["p_value"] < 0.05


def test_confidence_interval_brackets_mean():
    result = StatisticalTests().confidence_interval(pd.Series([10, 12, 14, 16, 18]))
    assert result["lower"] < result["mean"] < result["upper"]


def test_correlation_test_strength_and_direction():
    result = StatisticalTests().correlation_test([1, 2, 3, 4, 5], [2, 4, 6, 8, 10])
    assert result["correlation"] == 1.0
    assert bool(result["significant"]) is True
    assert "positive" in result["interpretation"]


def test_auto_clean_removes_duplicates_and_fills_missing():
    df = pd.DataFrame({"a": [1, 1, None, 4], "b": ["x", "x", None, "y"]})
    cleaned, message = DataPipeline().auto_clean(df)
    assert cleaned.isna().sum().sum() == 0
    assert len(cleaned) < len(df)
    assert "Auto-Cleaned" in message


def test_auto_clean_handles_none():
    cleaned, message = DataPipeline().auto_clean(None)
    assert cleaned is None
    assert "No data" in message


def test_scaler_pipeline_standardises_values():
    scaled = DataPipeline().get_scaler_pipeline().fit_transform(
        pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    )
    assert abs(float(scaled.mean())) < 1e-9


def test_monitor_keeps_only_last_ten_logs():
    monitor = SystemMonitor()
    for i in range(15):
        monitor.log_event("test", f"event-{i}")
    assert len(monitor.logs) == 10
    assert "event-14" in monitor.logs[-1]
    assert "ONLINE" in monitor.get_health_report()


def test_encrypt_decrypt_roundtrip():
    key = generate_key()
    token = encrypt_data("secret message", key)
    assert token != "secret message"
    assert decrypt_data(token, key) == "secret message"
