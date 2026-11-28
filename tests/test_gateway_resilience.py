import importlib
import io
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient
from PIL import Image
from prometheus_client import REGISTRY


def _sample_jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (96, 96), color=(120, 120, 120)).save(buf, format="JPEG")
    return buf.getvalue()


def _load_gateway(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("REFERENCE_STATS_PATH", str(tmp_path / "ref_stats.json"))
    monkeypatch.setenv("TELEMETRY_PATH", str(tmp_path / "telemetry.jsonl"))
    monkeypatch.setenv("SHADOW_ENABLED", "false")
    monkeypatch.setenv("ACTIVE_LEARNING_ENABLED", "false")
    monkeypatch.setenv("CONFIDENCE_THRESHOLD", "0.75")
    monkeypatch.setenv("CB_FAILURE_THRESHOLD", "2")

    gateway_dir = str(Path(__file__).resolve().parents[1] / "api-gateway")
    if gateway_dir not in sys.path:
        sys.path.insert(0, gateway_dir)

    for collector in list(REGISTRY._collector_to_names):
        try:
            REGISTRY.unregister(collector)
        except Exception:
            pass

    for mod_name in ["config", "circuit_breaker", "drift_tracker", "metrics", "s3_ingestor", "main"]:
        sys.modules.pop(mod_name, None)

    gw = importlib.import_module("main")
    return gw


def test_gateway_hot_reload_and_high_conf_tier1(tmp_path: Path, monkeypatch) -> None:
    gw = _load_gateway(tmp_path, monkeypatch)

    with TestClient(gw.app) as client:
        put_resp = client.put("/admin/config", json={"confidence_threshold": 0.60})
        assert put_resp.status_code == 200
        assert put_resp.json()["config"]["confidence_threshold"] == 0.60

        t1_mock_resp = MagicMock()
        t1_mock_resp.raise_for_status = MagicMock()
        t1_mock_resp.json.return_value = {
            "category": "Recycle",
            "confidence": 0.92,
            "probabilities": {"Recycle": 0.92, "Compost": 0.05, "Landfill": 0.03},
            "latency_ms": 12.5,
            "explanation": None,
        }
        gw.http_client.post = AsyncMock(return_value=t1_mock_resp)

        resp = client.post(
            "/predict",
            files={"file": ("can.jpg", _sample_jpeg_bytes(), "image/jpeg")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["category"] == "Recycle"
        assert body["tier_used"] == "tier1-mobilenetv4-onnx"
        assert body["escalated"] is False


def test_gateway_escalates_and_trips_circuit_breaker_on_tier2_failure(
    tmp_path: Path, monkeypatch
) -> None:
    gw = _load_gateway(tmp_path, monkeypatch)

    with TestClient(gw.app) as client:
        low_conf_t1 = MagicMock()
        low_conf_t1.raise_for_status = MagicMock()
        low_conf_t1.json.return_value = {
            "category": "Compost",
            "confidence": 0.40,
            "probabilities": {"Recycle": 0.30, "Compost": 0.40, "Landfill": 0.30},
            "latency_ms": 10.0,
            "explanation": None,
        }

        async def _post_side_effect(url, *args, **kwargs):
            if "/predict" in url and ("8001" in url or "tier1" in url):
                return low_conf_t1
            raise RuntimeError("Tier-2 unavailable")

        gw.http_client.post = AsyncMock(side_effect=_post_side_effect)

        for _ in range(2):
            r = client.post(
                "/predict",
                files={"file": ("tricky.jpg", _sample_jpeg_bytes(), "image/jpeg")},
            )
            assert r.status_code == 200
            assert r.json()["escalated"] is True
            assert r.json()["fallback_triggered"] is True
            assert r.json()["category"] == "Landfill"

        assert gw.circuit_breaker.state.name == "OPEN"