"""Tests for Path A Bulk Webcam Collector, Linear Interpolation, and Background OOD."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch
import zipfile

from fastapi.testclient import TestClient
import numpy as np

from conductor.app import app
from research.everyday_word_classifier import (
    BACKGROUND_LABEL,
    interpolate_short_landmark_gaps,
    linear_interpolate_same_class_pair,
    spatial_normalize_landmarks,
)


def _frames(x_base: float, count: int = 10, *, hands: bool = True) -> list[dict]:
    out = []
    for t in range(count):
        pose = [{"x": 0.4, "y": 0.5, "z": 0.0} for _ in range(33)]
        pose[11] = {"x": 0.4, "y": 0.5, "z": 0.0}
        pose[12] = {"x": 0.6, "y": 0.5, "z": 0.0}
        rh = (
            [{"x": x_base + 0.01 * j + 0.005 * t, "y": 0.45 - 0.004 * j, "z": 0.0} for j in range(21)]
            if hands
            else []
        )
        out.append(
            {
                "sequence": t,
                "captured_at_ms": float(t * 100),
                "landmarks": {"pose": pose, "face": [], "left_hand": [], "right_hand": rh},
            }
        )
    return out


def test_linear_interpolation_helpers():
    raw = np.ones((8, 162), dtype=np.float32)
    raw[3, 99] = np.nan
    raw[4, 99] = np.nan
    raw[2, 99] = 1.0
    raw[5, 99] = 4.0
    fixed = interpolate_short_landmark_gaps(raw, max_gap=3)
    assert np.isclose(fixed[3, 99], 2.0, atol=1e-4)
    assert np.isclose(fixed[4, 99], 3.0, atol=1e-4)

    a = np.zeros((10, 504), dtype=np.float32)
    b = np.ones((20, 504), dtype=np.float32) * 2.0
    mid = linear_interpolate_same_class_pair(a, b, alpha=0.5)
    assert mid.shape == (15, 504)
    assert np.allclose(mid, 1.0, atol=1e-4)


def test_spatial_normalization_is_translation_scale_and_roll_invariant():
    # Base clip: upright shoulders at (0.6, 0.5) and (0.4, 0.5) -> width 0.2, right hand at (0.55, 0.35)
    base = np.full((6, 54, 3), np.nan, dtype=np.float32)
    base[:, 0, :] = [0.6, 0.5, 0.0]  # L shoulder
    base[:, 1, :] = [0.4, 0.5, 0.0]  # R shoulder
    base[:, 33, :] = [0.55, 0.35, -0.02]  # R wrist

    # Transform: shift (+0.2, -0.1), scale 1.5x, rotate +12 deg around origin
    theta = np.deg2rad(12.0)
    c, s = float(np.cos(theta)), float(np.sin(theta))
    transformed = base.copy()
    for p in (0, 1, 33):
        x, y, z = base[:, p, 0] - 0.5, base[:, p, 1] - 0.5, base[:, p, 2]
        xr = (c * x - s * y) * 1.5 + 0.7
        yr = (s * x + c * y) * 1.5 + 0.4
        transformed[:, p, 0] = xr
        transformed[:, p, 1] = yr
        transformed[:, p, 2] = z * 1.5 + 0.1

    n1 = spatial_normalize_landmarks(base.reshape(6, 162)).reshape(6, 54, 3)
    n2 = spatial_normalize_landmarks(transformed.reshape(6, 162)).reshape(6, 54, 3)

    # Shoulders level at y=0, width=1.0, and right wrist matches across shift/scale/tilt!
    assert np.allclose(n1[:, 0, :2], [0.5, 0.0], atol=1e-4)
    assert np.allclose(n1[:, 1, :2], [-0.5, 0.0], atol=1e-4)
    assert np.allclose(n1[:, 33, :], n2[:, 33, :], atol=1e-3)
    # Unobserved landmarks stay NaN
    assert np.isnan(n1[:, 12, :]).all()


def test_collector_save_background_delete_and_export(tmp_path: Path):
    env = {"CONDUCTOR_COLLECTOR_DIR": str(tmp_path / "collected")}
    with patch.dict("os.environ", env), TestClient(app) as client:
        st0 = client.get("/api/collector/status").json()
        assert st0["total_clips"] == 0
        assert any(item["label"] == BACKGROUND_LABEL for item in st0["checklist"])

        # Save 3 clips for สวัสดี and 3 clips for __background__ (even without hands!)
        saved_ids = []
        for i in range(3):
            r = client.post("/api/collector/clip", json={"label": "สวัสดี", "signer_id": "me", "frames": _frames(0.3 + 0.02 * i)})
            assert r.status_code == 200
            saved_ids.append(r.json()["id"])
            rb = client.post("/api/collector/clip", json={"label": BACKGROUND_LABEL, "signer_id": "me", "frames": _frames(0.5, hands=False)})
            assert rb.status_code == 200

        st1 = client.get("/api/collector/status").json()
        assert st1["total_clips"] == 6
        assert st1["can_export"] is True

        # Export Colab fine-tuning bundle ZIP (to temp path via direct method check or endpoint)
        exp = client.post("/api/collector/export")
        assert exp.status_code == 200
        body = exp.json()
        assert body["webcam_clips"] == 6
        zpath = Path(body["zip_path"])
        assert zpath.is_file()
        with zipfile.ZipFile(zpath) as zf:
            assert "manifest.jsonl" in zf.namelist()
            assert "research/everyday_word_classifier.py" in zf.namelist()

        # Delete one clip
        d = client.delete(f"/api/collector/clip/{saved_ids[0]}")
        assert d.status_code == 200
        assert client.get("/api/collector/status").json()["total_clips"] == 5
