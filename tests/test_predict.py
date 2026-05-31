import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi.testclient import TestClient


def _mock_model(n_features=2):
    model = MagicMock()
    model.n_features_in_ = n_features
    model.predict.return_value = [1]
    model.predict_proba.return_value = [[0.1, 0.9]]
    return model


def test_health():
    from serving.app import app
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_metrics_endpoint():
    from serving.app import app
    client = TestClient(app)
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "model_accuracy" in resp.text


def test_predict_returns_prediction():
    with patch("serving.app.load_latest_model", return_value=_mock_model(2)), \
         patch("serving.app.load_metadata", return_value={"accuracy": 0.95}):
        from serving import app as app_module
        import importlib
        importlib.reload(app_module)
        client = TestClient(app_module.app)
        resp = client.post("/predict", json={"features": [0.5, 0.3]})
        assert resp.status_code == 200
        data = resp.json()
        assert "prediction" in data
        assert "confidence" in data


def test_predict_wrong_feature_count():
    with patch("serving.app.load_latest_model", return_value=_mock_model(2)), \
         patch("serving.app.load_metadata", return_value={"accuracy": 0.95}):
        from serving.app import app
        client = TestClient(app)
        resp = client.post("/predict", json={"features": [0.5, 0.3, 0.1]})
        assert resp.status_code == 422
