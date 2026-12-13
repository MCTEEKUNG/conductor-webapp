"""Behavioral tests for Few-Shot custom sign bank and OpenAI gloss refiner endpoints."""
from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from conductor.app import app


def _hand_frames(x_offset: float, y_offset: float, count: int = 8) -> list[dict]:
    frames = []
    for t in range(count):
        pose = [{"x": 0.4 + 0.01 * (i % 2), "y": 0.5, "z": 0.0} for i in range(33)]
        pose[11] = {"x": 0.4, "y": 0.5, "z": 0.0}
        pose[12] = {"x": 0.6, "y": 0.5, "z": 0.0}
        face = [{"x": 0.5, "y": 0.3, "z": 0.0} for _ in range(468)]
        right_hand = [
            {"x": x_offset + 0.01 * j + 0.002 * t, "y": y_offset - 0.008 * j, "z": 0.0}
            for j in range(21)
        ]
        frames.append(
            {
                "sequence": t,
                "captured_at_ms": 1000 + t * 100,
                "landmarks": {
                    "pose": pose,
                    "face": face,
                    "left_hand": [],
                    "right_hand": right_hand,
                },
            }
        )
    return frames


def test_fewshot_sign_enroll_match_and_delete(tmp_path: Path):
    bank_file = tmp_path / "bank.json"
    env = {
        "CONDUCTOR_ADAPTER": "",
        "CONDUCTOR_CHECKPOINT": str(tmp_path / "missing.pt"),
        "CONDUCTOR_WORD_CHECKPOINT": str(tmp_path / "missing_word.pt"),
        "CONDUCTOR_SIGN_BANK_PATH": str(bank_file),
    }
    with patch.dict("os.environ", env), TestClient(app) as client:
        assert client.get("/api/signs").json()["signs"] == []

        # Hand-less frames must be rejected
        empty_frames = [
            {"sequence": i, "captured_at_ms": i * 100, "landmarks": {"pose": [], "face": [], "left_hand": [], "right_hand": []}}
            for i in range(4)
        ]
        bad = client.post("/api/signs/enroll", json={"label": "สวัสดี", "frames": empty_frames})
        assert bad.status_code == 400

        # Enroll two clearly distinct signs
        r1 = client.post("/api/signs/enroll", json={"label": "สวัสดี", "frames": _hand_frames(0.25, 0.35)})
        assert r1.status_code == 200
        assert r1.json()["sample_count"] == 1

        r2 = client.post("/api/signs/enroll", json={"label": "โรงพยาบาล", "frames": _hand_frames(0.75, 0.72)})
        assert r2.status_code == 200
        assert r2.json()["total_signs"] == 2

        status = client.get("/api/status").json()
        assert status["custom_sign_count"] == 2

        # Match slightly perturbed version of "โรงพยาบาล"
        m = client.post("/api/signs/match", json={"frames": _hand_frames(0.74, 0.71), "top_k": 3})
        assert m.status_code == 200
        body = m.json()
        assert body["hand_detected"] is True
        assert body["matches"][0]["label"] == "โรงพยาบาล"
        assert body["matches"][0]["confidence_pct"] > body["matches"][1]["confidence_pct"]

        # Delete sign
        d = client.delete("/api/signs/สวัสดี")
        assert d.status_code == 200
        assert [s["label"] for s in client.get("/api/signs").json()["signs"]] == ["โรงพยาบาล"]


def test_single_custom_sign_does_not_hijack_unrelated_word(tmp_path: Path):
    """Regression: a single custom sign in the bank must NOT inflate to ~90% on unrelated clips."""
    import numpy as np
    from research.sentence_v2_adapter import FewShotSignBank

    word_ckpt = Path("runs/everyday_word_classifier_v2_130w/best.pt")
    ann_dir = Path("data/processed/everyday_words/features/annerez")
    if not (word_ckpt.is_file() and (ann_dir / "rain_9.npy").is_file() and (ann_dir / "hello_9.npy").is_file()):
        return

    bank = FewShotSignBank(tmp_path / "bank.json")
    bank.enroll("Six Seven", np.load(ann_dir / "rain_9.npy"))

    # Completely different sign ("hello") must NOT get inflated confidence!
    unrelated = bank.match(np.load(ann_dir / "hello_9.npy"), top_k=3)
    assert unrelated["matches"][0]["confidence_pct"] == 0.0

    # Same sign ("rain_10") must still match strongly!
    same = bank.match(np.load(ann_dir / "rain_10.npy"), top_k=3)
    assert same["matches"][0]["label"] == "Six Seven"
    assert same["matches"][0]["confidence_pct"] >= 85.0


def test_refine_glosses_fallback_and_openai_mock():
    with patch.dict("os.environ", {"OPENAI_API_KEY": ""}), TestClient(app) as client:
        assert client.get("/api/status").json()["llm_available"] is False
        res = client.post("/api/refine", json={"glosses": ["ฉัน", "ปวดหัว", "ไป", "โรงพยาบาล"]})
        assert res.status_code == 200
        data = res.json()
        assert data["llm_used"] is False
        assert data["text"] == "ฉัน ปวดหัว ไป โรงพยาบาล"

    fake_resp = json.dumps(
        {"choices": [{"message": {"content": "ฉันปวดหัว อยากไปโรงพยาบาลครับ"}}]},
        ensure_ascii=False,
    ).encode("utf-8")

    class _FakeResp(BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    with patch.dict("os.environ", {"OPENAI_API_KEY": "sk-test-key", "OPENAI_MODEL": "gpt-4o-mini"}), \
         patch("urllib.request.urlopen", return_value=_FakeResp(fake_resp)), \
         TestClient(app) as client:
        assert client.get("/api/status").json()["llm_available"] is True
        res = client.post("/api/refine", json={"glosses": ["ฉัน", "ปวดหัว", "ไป", "โรงพยาบาล"]})
        assert res.status_code == 200
        data = res.json()
        assert data["llm_used"] is True
        assert data["text"] == "ฉันปวดหัว อยากไปโรงพยาบาลครับ"
