"""Sentence-first mode: no silent fallback to words, and the opt-in hands-masked grounding gate."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import conductor.app as app_mod
from conductor.grounding import grounding_check


def _frames(n: int = 10) -> list[dict[str, Any]]:
    return [
        {
            "sequence": i,
            "captured_at_ms": float(i * 100),
            "landmarks": {
                "pose": [{"x": 0.4, "y": 0.5, "z": 0.0}] * 17,
                "right_hand": [{"x": 0.5 + 0.05 * (i % 3), "y": 0.5, "z": 0.0}] * 21,
            },
        }
        for i in range(n)
    ]


@pytest.fixture
def sentence_ready(monkeypatch):
    import research.sentence_v2_adapter as adapter

    monkeypatch.setattr(adapter, "resolve_v2_checkpoint_path", lambda *a, **k: Path("fake.pt"))
    monkeypatch.setattr(app_mod, "get_gloss_ctc_model", lambda: None)
    calls: list[bool] = []

    def install(normal: str, masked: str) -> list[bool]:
        def fake_run(raw, mask_hands=False):
            calls.append(bool(mask_hands))
            return masked if mask_hands else normal

        monkeypatch.setattr(app_mod, "_run_sentence_clip", fake_run)
        return calls

    return install


def _post(body: dict[str, Any]) -> dict[str, Any]:
    res = TestClient(app_mod.app).post("/api/auto-translate", json={"frames": _frames(), **body})
    assert res.status_code == 200
    return res.json()


def test_sentence_mode_without_model_never_falls_back_to_words(monkeypatch):
    import research.sentence_v2_adapter as adapter

    monkeypatch.setattr(adapter, "resolve_v2_checkpoint_path", lambda *a, **k: None)

    def must_not_run(*a, **k):
        raise AssertionError("word classifier must not run in sentence mode")

    monkeypatch.setattr(app_mod, "_match_clip_combined", must_not_run)
    body = _post({"mode_preference": "sentence"})
    assert body["route"] == "sentence_model_unavailable"
    assert body["ignored"] is True
    assert body["text"] == ""


def test_grounding_off_by_default_runs_model_once(sentence_ready):
    calls = sentence_ready("กิจกรรมนี้เราจะเรียนรู้", "กิจกรรมนี้เราจะเรียนรู้")
    body = _post({"mode_preference": "sentence"})
    assert body["route"] == "sentence_model"
    assert body["text"] == "กิจกรรมนี้เราจะเรียนรู้"
    assert calls == [False]
    assert "grounding" not in body


def test_grounding_gate_rejects_output_that_ignores_the_hands(sentence_ready):
    calls = sentence_ready("กิจกรรมนี้เราจะเรียนรู้", "กิจกรรมนี้ เราจะเรียนรู้")
    body = _post({"mode_preference": "sentence", "require_grounding": True})
    assert calls == [False, True]
    assert body["route"] == "ignored_ungrounded"
    assert body["ignored"] is True
    assert body["text"] == ""
    assert body["grounding"]["similarity"] == 100.0


def test_grounding_gate_keeps_output_that_depends_on_the_hands(sentence_ready):
    sentence_ready("กิจกรรมนี้เราจะเรียนรู้", "ครับ")
    body = _post({"mode_preference": "sentence", "require_grounding": True})
    assert body["route"] == "sentence_model"
    assert body["text"] == "กิจกรรมนี้เราจะเรียนรู้"
    assert body["grounding"]["grounded"] is True


def test_grounding_gate_also_covers_gloss_ctc_path(monkeypatch, sentence_ready):
    import research.gloss_ctc_sentence as ctc_mod

    sentence_ready("unused", "unused")
    monkeypatch.setattr(app_mod, "get_gloss_ctc_model", lambda: (object(), ["a"]))
    monkeypatch.setattr(
        ctc_mod, "predict_gloss_ctc", lambda model, vocab, raw, device="cpu", mask_hands=False: {"glosses": ["ฉัน", "กิน"]}
    )
    body = _post({"mode_preference": "sentence", "require_grounding": True})
    assert body["route"] == "ignored_ungrounded"
    assert body["reason"] == "ungrounded_output"


def test_empty_gloss_ctc_abstains_instead_of_mt5_fallback(monkeypatch, sentence_ready):
    import research.gloss_ctc_sentence as ctc_mod

    calls = sentence_ready("กิจกรรมนี้เราจะเรียนรู้", "x")
    monkeypatch.setattr(app_mod, "get_gloss_ctc_model", lambda: (object(), ["a"]))
    monkeypatch.setattr(ctc_mod, "predict_gloss_ctc", lambda *a, **k: {"glosses": []})
    body = _post({"mode_preference": "sentence"})
    assert body["route"] == "ignored_no_glosses"
    assert body["ignored"] is True and body["text"] == ""
    assert calls == []  # the mT5 sentence model must not run


def test_grounding_check_empty_output_is_never_grounded():
    assert grounding_check("", "", max_similarity=90)["grounded"] is False


def test_grounding_check_scores():
    assert grounding_check("สวัสดี ครับ", "สวัสดีครับ", max_similarity=90)["grounded"] is False
    assert grounding_check("สวัสดีครับ", "", max_similarity=90)["grounded"] is True
    far = grounding_check("กิจกรรมนี้เราจะเรียนรู้", "ขนมปัง", max_similarity=90)
    assert far["grounded"] is True and far["similarity"] < 20
