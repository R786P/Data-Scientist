"""Tests for the standalone ``/api/*`` blueprint in ``core/api_helpers.py``."""

import pytest
from flask import Flask

from core.api_helpers import api_bp


@pytest.fixture()
def client():
    app = Flask(__name__)
    app.config.update(TESTING=True)
    app.register_blueprint(api_bp)
    return app.test_client()


def test_forecast_happy_path(client):
    response = client.post(
        "/api/forecast", json={"series": [1, 2, 3, 4], "periods": 2}
    )
    assert response.status_code == 200
    data = response.get_json()
    assert len(data["forecast"]) == 2
    assert data["trend"].startswith("↗")


def test_forecast_rejects_short_series(client):
    response = client.post("/api/forecast", json={"series": [1, 2]})
    assert response.status_code == 400


def test_forecast_rejects_non_numeric_series(client):
    response = client.post("/api/forecast", json={"series": ["a", "b", "c"]})
    assert response.status_code == 400


def test_ab_test_returns_expected_fields(client):
    response = client.post(
        "/api/ab_test", json={"groupA": [1, 2, 3, 4], "groupB": [5, 6, 7, 8]}
    )
    assert response.status_code == 200
    assert {"statistic", "p_value", "significant"} <= set(response.get_json())


def test_ab_test_rejects_small_groups(client):
    response = client.post("/api/ab_test", json={"groupA": [1], "groupB": [2]})
    assert response.status_code == 400


def test_hf_status_without_configuration(client):
    response = client.get("/api/hf_status")
    assert response.status_code == 200
    assert response.get_json()["status"] == "none"
