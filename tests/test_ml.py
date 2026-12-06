"""Tests for the offline ML inference engine in ``core.ml``."""

import numpy as np
import pytest

from core.ml import MLModels


@pytest.fixture()
def ml():
    model = MLModels()
    # Force the deterministic rule-based code paths, regardless of whether the
    # shipped .pkl models happen to be present.
    model.models = {}
    return model


def test_forecast_sales_fallback(ml):
    result = ml.forecast_sales(
        {"ad_spend": 60000, "previous_month_sales": 250000}
    )
    assert result["predicted_sales"] == pytest.approx(250000 * 1.1 + 60000 * 0.3)
    assert result["confidence"] == "Medium"


def test_predict_churn_fallback_returns_percentage(ml):
    result = ml.predict_churn(
        {"age": 42, "monthly_spend": 850, "support_calls": 3}
    )
    assert result["churn_probability"].endswith("%")
    assert "RISK" in result["risk_level"]


def test_segment_customer_fallback(ml):
    result = ml.segment_customer(
        {"annual_spend": 180000, "purchase_frequency": 15}
    )
    assert result["segment"] == "Gold"


def test_detect_outliers_finds_extreme_value(ml):
    result = ml.detect_outliers([12000, 13500, 11800, 45000, 12200])
    assert result["outlier_count"] == 1
    assert 45000.0 in result["outlier_values"]


def test_detect_outliers_clean_data(ml):
    result = ml.detect_outliers([10, 11, 12, 13, 14])
    assert result["outlier_count"] == 0


def test_forecast_time_series_requires_three_points(ml):
    assert "error" in ml.forecast_time_series([1, 2])


def test_forecast_time_series_returns_requested_periods(ml):
    result = ml.forecast_time_series([100000, 115000, 130000, 145000], periods=3)
    assert len(result["forecast"]) == 3
    assert result["trend"].startswith("↗")


def test_explain_prediction_unknown_model(ml):
    result = ml.explain_prediction("missing", {})
    assert "not available" in result["explanation"]


def test_explain_prediction_uses_feature_importances(ml):
    class FakeModel:
        feature_importances_ = np.array([0.5, 0.3, 0.2])
        feature_names_in_ = np.array(["a", "b", "c"])

    ml.models["fake"] = FakeModel()
    result = ml.explain_prediction("fake", {})
    assert result["top_drivers"][0]["feature"] == "a"
    assert result["top_drivers"][0]["importance"] == 50.0
