"""Webcam everyday-SENTENCE collector (gloss-annotated, for Gloss-CTC fine-tuning).

The word collector (`dataset_collector.py`) stores `granularity="isolated_word"` clips, which AGENTS.md
forbids in sentence training. The sentence route's bottleneck is that Gloss-CTC (trained on NECTEC lesson
interpreters) does not recognise everyday signing by unseen signers (RSI run 2, wiki
`models/sentence-route-realclip-eval.md`). This collector records continuous everyday sentences with their
TSL gloss order so they can be used for sentence-level training:

- a clip needs >= 2 glosses (a single gloss is an isolated word and is refused);
- records are `granularity="sentence"`, `label_quality="weak"` (self-labelled, not expert-reviewed);
- export splits are signer-disjoint when >= 2 signers exist, else gloss-sequence-disjoint
  (the same sentence never appears in two splits) and the export says it is NOT signer-independent.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_SENTENCE_DIR = Path("data/collected_sentences")
MIN_GLOSSES = 2
MIN_FRAMES_PER_GLOSS = 4


def normalise_glosses(gloss: str) -> list[str]:
    """Split a gloss string on whitespace or '|' and drop empties."""
    return [g for g in str(gloss or "").replace("|", " ").split() if g]


class SentenceDatasetCollector:
    """Thread-safe local collector of gloss-annotated continuous sentence clips."""

    def __init__(self, root_dir: Path | None = None) -> None:
        env_dir = os.environ.get("CONDUCTOR_SENTENCE_COLLECTOR_DIR", "").strip()
        self.root_dir = Path(root_dir or env_dir or DEFAULT_SENTENCE_DIR)
        self.index_path = self.root_dir / "index.json"
        self._lock = threading.Lock()
        self._records: list[dict[str, Any]] = []
        if self.index_path.is_file():
            try:
                data = json.loads(self.index_path.read_text(encoding="utf-8"))
                self._records = [r for r in data if isinstance(r, dict) and r.get("id")]
            except (OSError, ValueError):
                self._records = []

    def _save(self) -> None:
        self.root_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._records, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.index_path)

    def save_clip(self, gloss: str, raw_landmarks: np.ndarray, *, text: str = "", signer_id: str = "me") -> dict[str, Any]:
        glosses = normalise_glosses(gloss)
        if len(glosses) < MIN_GLOSSES:
            raise ValueError("ประโยคต้องมีอย่างน้อย 2 คำภาษามือ (คำเดี่ยวให้บันทึกในชุดคำ ไม่ใช่ชุดประโยค)")
        signer = signer_id.strip() or "me"
        arr = np.asarray(raw_landmarks, dtype=np.float32)
        # >= MIN_FRAMES_PER_GLOSS frames (10 FPS) per gloss: NECTEC median is ~5 frames/word, and auto-commit can
        # split a sentence when the hands drop - such fragments must not be saved with the full sentence label.
        if arr.ndim != 2 or arr.shape[1] != 162 or len(arr) < MIN_FRAMES_PER_GLOSS * len(glosses):
            raise ValueError("คลิปสั้นเกินไปสำหรับจำนวนคำในประโยค กรุณาทำท่าให้ครบทั้งประโยค")
        hand_ratio = float(np.isfinite(arr[:, 36:]).any(axis=1).mean())
        if hand_ratio < 0.3:
            raise ValueError("มองไม่เห็นมือในคลิปเป็นส่วนใหญ่ กรุณายกมือให้อยู่ในเฟรมแล้วลองใหม่")
        clip_id = f"ws_{uuid.uuid4().hex[:12]}"
        rel = Path("clips") / f"{clip_id}.npy"
        abs_path = self.root_dir / rel
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = abs_path.with_suffix(".npy.tmp")
        with tmp.open("wb") as fh:
            np.save(fh, arr, allow_pickle=False)
        os.replace(tmp, abs_path)
        rec = {
            "id": clip_id,
            "source_video_id": clip_id,
            "topic": "everyday_sentence_webcam",
            "dataset": "webcam_sentence_collector",
            "signer_id": signer,
            "gloss": " ".join(glosses),
            "text": text.strip() or " ".join(glosses),
            "text_type": "self_labelled_gloss_sentence" if not text.strip() else "self_labelled_thai_sentence",
            "granularity": "sentence",
            "label_quality": "weak",
            "training_eligible": True,
            "rights_status": "own_recording",
            "frames": int(len(arr)),
            "hand_ratio": round(hand_ratio, 3),
            "features_path": rel.as_posix(),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            self._records.append(rec)
            self._save()
            total = len(self._records)
        return {**rec, "total_clips": total}

    def delete_clip(self, clip_id: str) -> bool:
        with self._lock:
            target = next((r for r in self._records if r["id"] == clip_id), None)
            if target is None:
                return False
            self._records = [r for r in self._records if r["id"] != clip_id]
            self._save()
        fp = self.root_dir / str(target["features_path"])
        if fp.is_file():
            fp.unlink()
        return True

    def status(self) -> dict[str, Any]:
        with self._lock:
            recs = list(self._records)
        signers = Counter(r["signer_id"] for r in recs)
        vocab = Counter(g for r in recs for g in r["gloss"].split())
        return {
            "total_clips": len(recs),
            "signers": dict(signers),
            "distinct_sentences": len({r["gloss"] for r in recs}),
            "gloss_vocab": dict(vocab.most_common()),
            "recent_clips": list(reversed(recs[-12:])),
            "can_export": len(recs) >= 3,
        }

    @staticmethod
    def assign_splits(recs: list[dict[str, Any]]) -> tuple[dict[str, str], str, bool]:
        """Return ({id: split}, strategy, signer_independent)."""
        # Hold out the signers with the FEWEST clips (ties by name) so the main recorder stays in train.
        counts = Counter(r["signer_id"] for r in recs)
        signers = sorted(counts, key=lambda s: (counts[s], s))
        if len(signers) >= 2:
            held = {signers[0]: "test"}
            if len(signers) >= 3:
                held[signers[1]] = "dev"
            return ({r["id"]: held.get(r["signer_id"], "train") for r in recs},
                    "signer-disjoint (held-out signers: " + ", ".join(sorted(held)) + ")", True)

        def bucket(gloss: str) -> str:
            h = int(hashlib.sha256(gloss.encode("utf-8")).hexdigest(), 16) % 10
            return "test" if h == 0 else "dev" if h == 1 else "train"

        return ({r["id"]: bucket(r["gloss"]) for r in recs},
                "gloss-sequence-disjoint, single signer (NOT signer-independent)", False)

    def export_manifest_bundle(self, output_zip: Path) -> dict[str, Any]:
        with self._lock:
            recs = [r for r in self._records if (self.root_dir / r["features_path"]).is_file()]
        if len(recs) < 3:
            raise ValueError("ต้องมีคลิปประโยคอย่างน้อย 3 คลิปก่อน Export")
        splits, strategy, signer_independent = self.assign_splits(recs)
        rows = []
        for r in recs:
            row = {k: v for k, v in r.items() if k not in ("hand_ratio", "frames", "created_at_utc")}
            row["split"] = splits[r["id"]]
            row["features_path"] = f"features/{Path(r['features_path']).name}"
            rows.append(row)
        output_zip.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_zip.with_suffix(".zip.tmp")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
            for r in recs:
                zf.write(self.root_dir / r["features_path"], arcname=f"features/{Path(r['features_path']).name}")
        os.replace(tmp, output_zip)
        return {
            "zip_path": str(output_zip),
            "bytes": int(output_zip.stat().st_size),
            "sha256": hashlib.sha256(output_zip.read_bytes()).hexdigest(),
            "total_clips": len(rows),
            "split_counts": dict(Counter(x["split"] for x in rows)),
            "split_strategy": strategy,
            "signer_independent": signer_independent,
        }
