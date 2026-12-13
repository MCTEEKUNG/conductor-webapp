"""Behavioral tests for the Kinematic Auto-Router and /api/auto-translate endpoint."""
from __future__ import annotations

import numpy as np

from conductor.auto_router import analyze_signing_cadence


def _synth_clip(
    total_frames: int,
    active_intervals: list[tuple[int, int, float]],
    *,
    fps: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate [T, 162] landmarks with controlled active hand motion bursts."""
    raw = np.full((total_frames, 162), np.nan, dtype=np.float32)
    raw[:, 0:3] = [0.4, 0.5, 0.0]
    raw[:, 3:6] = [0.6, 0.5, 0.0]
    # Keep resting hand visible at fixed position outside bursts
    rh = np.zeros((total_frames, 21, 3), dtype=np.float32)
    for j in range(21):
        rh[:, j, 0] = 0.5 + 0.005 * j
        rh[:, j, 1] = 0.7 - 0.005 * j
    for start, end, freq in active_intervals:
        t = np.arange(end - start, dtype=np.float32) / fps
        # Sinusoidal multi-peak hand trajectory
        dx = 0.14 * np.sin(2.0 * np.pi * freq * t)
        dy = 0.10 * np.cos(2.0 * np.pi * freq * t)
        rh[start:end, :, 0] += dx[:, None]
        rh[start:end, :, 1] += dy[:, None]
    raw[:, 99:162] = rh.reshape(total_frames, 63)
    ts = np.arange(total_frames, dtype=np.float64) * (1000.0 / fps)
    return raw, ts


def test_auto_router_detects_single_isolated_word():
    # 1.2s single sign burst
    raw, ts = _synth_clip(18, [(2, 14, 0.8)])
    res = analyze_signing_cadence(raw, ts, sentence_model_available=True)
    assert res["route"] == "single_word"
    assert len(res["bursts"]) == 1


def test_auto_router_detects_paused_word_sequence():
    # Two distinct words (0.2s..1.2s and 2.1s..3.1s) separated by 0.9s resting pause
    raw, ts = _synth_clip(36, [(2, 12, 1.0), (21, 31, 1.0)])
    res = analyze_signing_cadence(raw, ts, sentence_model_available=True)
    assert res["route"] == "word_sequence"
    assert len(res["bursts"]) == 2


def test_auto_router_keeps_slow_single_word_out_of_sentence_model():
    # A slow 3.0s isolated sign with 2 motion peaks should stay single_word (not trigger STEM sentence hallucinations)
    raw, ts = _synth_clip(34, [(2, 32, 0.35)])
    res = analyze_signing_cadence(raw, ts, sentence_model_available=True)
    assert res["route"] == "single_word"
    assert len(res["bursts"]) == 1


def test_auto_router_detects_continuous_multi_word_sentence():
    # 4.2s continuous active signing with >= 4 distinct motion peaks and no resting pause
    raw, ts = _synth_clip(46, [(2, 44, 1.0)])
    res = analyze_signing_cadence(raw, ts, sentence_model_available=True)
    assert res["route"] == "sentence_model"
    assert len(res["bursts"]) == 1
    assert res["bursts"][0]["motion_peaks"] >= 4


def test_auto_translate_confidence_gate_filters_phantom_noise(monkeypatch):
    from fastapi.testclient import TestClient
    import conductor.app as app_mod

    monkeypatch.setattr(
        app_mod,
        "_match_clip_combined",
        lambda raw, top_k=3: {
            "hand_detected": True,
            "matches": [{"label": "พนักงานขาย", "similarity": 0.14, "confidence_pct": 14.0, "source": "word_model"}],
            "using_word_model": True,
        },
    )
    frames = [
        {
            "sequence": i,
            "captured_at_ms": float(i * 100),
            "landmarks": {
                "pose": [{"x": 0.4, "y": 0.5, "z": 0.0}] * 17,
                "right_hand": [{"x": 0.5 + 0.05 * (i % 3), "y": 0.5, "z": 0.0}] * 21,
            },
        }
        for i in range(10)
    ]
    client = TestClient(app_mod.app)
    res = client.post("/api/auto-translate", json={"frames": frames, "min_confidence_pct": 35.0})
    assert res.status_code == 200
    body = res.json()
    assert body["route"] == "ignored_low_confidence"
    assert body["ignored"] is True
    assert body["text"] == ""
    assert body["glosses"] == []


def test_auto_router_bridges_brief_breath_pause_in_long_continuous_sentence():
    # 5.0s continuous signing with only a brief 0.5s mid-sentence dip and hands always visible -> sentence_model
    raw, ts = _synth_clip(54, [(2, 24, 1.0), (29, 52, 1.0)])
    res = analyze_signing_cadence(raw, ts, sentence_model_available=True)
    assert res["route"] == "sentence_model"


def test_auto_translate_ood_entropy_gate_rejects_sentence_fragment_spike(monkeypatch):
    from fastapi.testclient import TestClient
    import conductor.app as app_mod

    monkeypatch.setattr(
        app_mod,
        "_match_clip_combined",
        lambda raw, top_k=3: {
            "hand_detected": True,
            "matches": [
                {
                    "label": "เข้าใจ",
                    "similarity": 0.868,
                    "confidence_pct": 86.8,
                    "source": "word_model",
                    "entropy": 3.49,
                    "logit_margin": 0.85,
                    "in_distribution": False,
                }
            ],
            "using_word_model": True,
        },
    )
    frames = [
        {
            "sequence": i,
            "captured_at_ms": float(i * 100),
            "landmarks": {
                "pose": [{"x": 0.4, "y": 0.5, "z": 0.0}] * 17,
                "right_hand": [{"x": 0.5 + 0.05 * (i % 3), "y": 0.5, "z": 0.0}] * 21,
            },
        }
        for i in range(10)
    ]
    client = TestClient(app_mod.app)
    res = client.post("/api/auto-translate", json={"frames": frames, "mode_preference": "word"})
    assert res.status_code == 200
    body = res.json()
    assert body["route"] == "ignored_low_confidence"
    assert body["reason"] == "ood_entropy_margin_gate"
    assert body["text"] == ""
