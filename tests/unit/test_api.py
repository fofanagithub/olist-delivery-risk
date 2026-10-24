from datetime import UTC, datetime

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from olist.api import main
from olist.ml.features import FEATURES
from olist.ml.models import LgbmConfig, fit_lgbm


@pytest.fixture
def client(feature_frame, monkeypatch):
    model = fit_lgbm(
        LgbmConfig(n_estimators=50),
        feature_frame,
        feature_frame["is_late"].astype(int).to_numpy(),
        pd.Timestamp("2018-07-01"),
        seed=0,
    )
    loaded = main.LoadedModel(model, "7", 0.2, datetime.now(UTC))
    monkeypatch.setattr(
        main.store, "load_champion", lambda: setattr(main.store, "_current", loaded) or loaded
    )
    monkeypatch.setattr(main.store, "_current", loaded)
    monkeypatch.setattr(main, "risk_percentile", lambda version, p: None)  # no warehouse
    with TestClient(main.app) as c:
        yield c


def _payload(feature_frame):
    row = feature_frame.iloc[0][list(FEATURES)].to_dict()
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}


def test_health_reports_model_version(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_version"] == "7"


def test_predict_returns_probability_alert_and_reasons(client, feature_frame):
    r = client.post("/v1/predict", json=_payload(feature_frame))
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 <= body["late_probability"] <= 1
    assert body["alert_rule"] == "static_threshold"
    assert body["is_alert"] == (body["late_probability"] >= 0.2)
    assert len(body["top_reasons"]) <= 3
    assert all(reason["contribution"] > 0 for reason in body["top_reasons"])


def test_missing_features_are_allowed_unknown_fields_are_not(client, feature_frame):
    assert client.post("/v1/predict", json={}).status_code == 200
    bad = _payload(feature_frame) | {"delivered_to_customer_at": "2018-01-01"}
    assert client.post("/v1/predict", json=bad).status_code == 422  # no label leakage via the API


def test_service_unavailable_without_model(client, monkeypatch, feature_frame):
    monkeypatch.setattr(main.store, "_current", None)
    assert client.post("/v1/predict", json=_payload(feature_frame)).status_code == 503
    assert client.get("/health").json()["status"] == "degraded"


def test_reload_requires_admin_token(client, monkeypatch):
    from pydantic import SecretStr

    settings = main.get_settings()
    monkeypatch.setattr(settings, "admin_token", SecretStr("s3cret"))
    assert client.post("/v1/model/reload").status_code == 401
    assert client.post("/v1/model/reload", headers={"X-Admin-Token": "s3cret"}).status_code == 200


def test_rank_based_alert_when_recent_scores_exist(client, feature_frame, monkeypatch):
    monkeypatch.setattr(main, "risk_percentile", lambda version, p: 0.95)
    body = client.post("/v1/predict", json=_payload(feature_frame)).json()
    assert body["alert_rule"] == "daily_quota_vs_recent_scores"
    assert body["risk_percentile"] == 0.95 and body["is_alert"] is True
