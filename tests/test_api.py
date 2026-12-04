import subprocess
import sys

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")


def test_predict_endpoint(tmp_path, monkeypatch):
    subprocess.run([sys.executable, "train.py", "--synthetic", "--out", str(tmp_path)], check=True)
    monkeypatch.setenv("ARTIFACTS", str(tmp_path))
    import importlib

    import api

    importlib.reload(api)
    from fastapi.testclient import TestClient

    client = TestClient(api.app)
    feats = {f"V{i}": 0.0 for i in range(1, 29)} | {"Amount": 12.5}
    r = client.post("/predict", json={"features": feats})
    assert r.status_code == 200 and 0 <= r.json()["fraud_score"] <= 1
    assert client.post("/predict", json={"features": {"V1": 1}}).status_code == 422
