"""Everyday-sentence collector: sentence-only records that the sentence trainers accept."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import conductor.app as app_mod
from conductor.sentence_collector import SentenceDatasetCollector
from research.manifest import select_training_records, validate
from research.train_sentence_colab import assert_sentence_only_records


def _clip(seed: int, frames: int = 24) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = np.full((frames, 162), np.nan, dtype=np.float32)
    arr[:, 0:6] = [0.4, 0.5, 0.0, 0.6, 0.5, 0.0]
    t = np.linspace(0, 1, frames, dtype=np.float32)
    for j in range(21):
        arr[:, 99 + j * 3] = 0.3 + 0.1 * (seed % 3) + 0.004 * j + 0.05 * np.sin(2 * np.pi * t + seed)
        arr[:, 99 + j * 3 + 1] = 0.4 + 0.04 * np.cos(2 * np.pi * t + seed) + rng.normal(0, 0.002, frames)
        arr[:, 99 + j * 3 + 2] = 0.0
    return arr


def test_single_gloss_is_refused_as_isolated_word(tmp_path: Path):
    col = SentenceDatasetCollector(tmp_path)
    with pytest.raises(ValueError, match="อย่างน้อย 2 คำ"):
        col.save_clip("สวัสดี", _clip(0))
    assert col.status()["total_clips"] == 0


def test_export_is_sentence_only_signer_disjoint_and_trainable(tmp_path: Path):
    from research.gloss_ctc_sentence import train_gloss_ctc

    col = SentenceDatasetCollector(tmp_path / "col")
    sentences = ["สวัสดี ฉัน สบายดี", "ข้าว กิน แล้ว", "ห้องน้ำ ไหน"]
    for signer in ("a", "b", "c"):
        for i, s in enumerate(sentences * 3):
            col.save_clip(s, _clip(i % 3), signer_id=signer, text="" if i % 2 else "ประโยคไทย")
    info = col.export_manifest_bundle(tmp_path / "bundle.zip")
    assert info["signer_independent"] is True and info["split_counts"] == {"train": 9, "dev": 9, "test": 9}
    out = tmp_path / "unzipped"
    with zipfile.ZipFile(tmp_path / "bundle.zip") as zf:
        zf.extractall(out)
    rows = [json.loads(x) for x in (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert_sentence_only_records(rows)
    assert validate(rows) == []
    assert len(select_training_records(rows)) == 9
    by_split: dict[str, set[str]] = {}
    for r in rows:
        by_split.setdefault(r["split"], set()).add(r["signer_id"])
    assert by_split["train"].isdisjoint(by_split["test"]) and by_split["train"].isdisjoint(by_split["dev"])
    summary = train_gloss_ctc(out / "manifest.jsonl", tmp_path / "ctc", epochs=2, batch_size=4, min_gloss_count=1,
                              hidden_size=32, num_layers=1, num_heads=2, device="cpu")
    assert summary["train_examples"] == 9 and summary["vocab_size"] >= 5


def test_single_signer_export_is_labelled_not_signer_independent(tmp_path: Path):
    col = SentenceDatasetCollector(tmp_path)
    for i in range(6):
        col.save_clip(f"ฉัน กิน อาหาร{i}", _clip(i))
    info = col.export_manifest_bundle(tmp_path / "b.zip")
    assert info["signer_independent"] is False and "NOT signer-independent" in info["split_strategy"]


def test_main_recorder_stays_in_train_and_fragments_are_refused(tmp_path: Path):
    col = SentenceDatasetCollector(tmp_path)
    for i in range(6):
        col.save_clip("ฉัน กิน ข้าว", _clip(i), signer_id="me")  # default id; sorts after "friend1", so the old rule held "me" out
    col.save_clip("ฉัน กิน ข้าว", _clip(9), signer_id="friend1")
    splits, strategy, independent = SentenceDatasetCollector.assign_splits(col._records)
    by_signer = {r["signer_id"]: splits[r["id"]] for r in col._records}
    assert independent and by_signer == {"me": "train", "friend1": "test"} and "friend1" in strategy
    with pytest.raises(ValueError, match="สั้นเกินไป"):
        col.save_clip("ฉัน กิน ข้าว", _clip(1, frames=8))  # 8 frames for 3 glosses = an auto-commit fragment


def test_sentence_collector_api_round_trip(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CONDUCTOR_SENTENCE_COLLECTOR_DIR", str(tmp_path))
    frames = [{"sequence": i, "captured_at_ms": i * 100.0,
               "landmarks": {"pose": [{"x": 0.4, "y": 0.5, "z": 0.0}] * 17,
                             "right_hand": [{"x": 0.5 + 0.01 * i, "y": 0.5, "z": 0.0}] * 21}} for i in range(12)]
    client = TestClient(app_mod.app)
    bad = client.post("/api/sentence-collector/clip", json={"gloss": "สวัสดี", "frames": frames})
    assert bad.status_code == 400
    ok = client.post("/api/sentence-collector/clip", json={"gloss": "สวัสดี | ฉัน", "frames": frames, "signer_id": "x"})
    assert ok.status_code == 200 and ok.json()["granularity"] == "sentence" and ok.json()["gloss"] == "สวัสดี ฉัน"
    assert client.get("/api/sentence-collector/status").json()["total_clips"] == 1
    assert client.delete(f"/api/sentence-collector/clip/{ok.json()['id']}").status_code == 200
    assert client.get("/api/sentence-collector/status").json()["total_clips"] == 0
