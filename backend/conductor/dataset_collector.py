"""Bulk Webcam Everyday-Word & Background Dataset Collector (Path A).

Stores clean `[T, 162]` MediaPipe landmark clips locally under
`data/collected_webcam/` with `granularity="isolated_word"` (strictly separated
from sentence training per `AGENTS.md`), supports multi-signer tags and an
explicit `__background__` OOD/idle class, and exports a leakage-safe
train/dev/test Colab fine-tuning ZIP bundle with linear-interpolation
augmentation enabled.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import threading
import uuid
import zipfile
from typing import Any

import numpy as np

from research.everyday_word_classifier import BACKGROUND_LABEL

DEFAULT_COLLECTED_DIR = Path("data/collected_webcam")

RECOMMENDED_DEMO_VOCAB: list[dict[str, str]] = [
    {"label": BACKGROUND_LABEL, "display": "ท่าพัก / ไม่ใช่ภาษามือ (Background)", "group": "คัดกรอง OOD"},
    {"label": "สวัสดี", "display": "สวัสดี", "group": "ทักทาย"},
    {"label": "ขอบคุณ", "display": "ขอบคุณ", "group": "ทักทาย"},
    {"label": "ขอโทษ", "display": "ขอโทษ", "group": "ทักทาย"},
    {"label": "ใช่", "display": "ใช่", "group": "ตอบรับ/ปฏิเสธ"},
    {"label": "ไม่", "display": "ไม่ / ไม่ใช่", "group": "ตอบรับ/ปฏิเสธ"},
    {"label": "ได้", "display": "ได้", "group": "ตอบรับ/ปฏิเสธ"},
    {"label": "ไม่ได้", "display": "ไม่ได้", "group": "ตอบรับ/ปฏิเสธ"},
    {"label": "ฉัน", "display": "ฉัน", "group": "สรรพนาม"},
    {"label": "คุณ", "display": "คุณ", "group": "สรรพนาม"},
    {"label": "กิน", "display": "กิน", "group": "ชีวิตประจำวัน"},
    {"label": "ข้าว", "display": "ข้าว", "group": "ชีวิตประจำวัน"},
    {"label": "น้ำ", "display": "น้ำ", "group": "ชีวิตประจำวัน"},
    {"label": "หิว", "display": "หิว", "group": "ชีวิตประจำวัน"},
    {"label": "ช่วย", "display": "ช่วย", "group": "ช่วยเหลือ/สุขภาพ"},
    {"label": "เจ็บ", "display": "เจ็บ / ปวด", "group": "ช่วยเหลือ/สุขภาพ"},
    {"label": "ปวดหัว", "display": "ปวดหัว", "group": "ช่วยเหลือ/สุขภาพ"},
    {"label": "โรงพยาบาล", "display": "โรงพยาบาล", "group": "สถานที่"},
    {"label": "ห้องน้ำ", "display": "ห้องน้ำ", "group": "สถานที่"},
    {"label": "บ้าน", "display": "บ้าน", "group": "สถานที่"},
    {"label": "ไป", "display": "ไป", "group": "การกระทำ"},
    {"label": "กลับ", "display": "กลับ", "group": "การกระทำ"},
    {"label": "รอ", "display": "รอ", "group": "การกระทำ"},
    {"label": "เข้าใจ", "display": "เข้าใจ", "group": "สื่อสาร"},
    {"label": "ไม่รู้", "display": "ไม่รู้", "group": "สื่อสาร"},
    {"label": "ชื่อ", "display": "ชื่อ", "group": "คำถาม"},
    {"label": "อะไร", "display": "อะไร", "group": "คำถาม"},
    {"label": "ไหน", "display": "ที่ไหน / ไหน", "group": "คำถาม"},
    {"label": "เท่าไร", "display": "เท่าไร", "group": "คำถาม"},
    {"label": "ทำไม", "display": "ทำไม", "group": "คำถาม"},
    {"label": "วันนี้", "display": "วันนี้", "group": "เวลา/อากาศ"},
    {"label": "ร้อน", "display": "ร้อน", "group": "เวลา/อากาศ"},
    {"label": "หนาว", "display": "หนาว", "group": "เวลา/อากาศ"},
    {"label": "ฝนตก", "display": "ฝนตก", "group": "เวลา/อากาศ"},
    {"label": "ดี", "display": "ดี / สบายดี", "group": "ความรู้สึก"},
]


class WebcamDatasetCollector:
    """Thread-safe local webcam isolated-word & background clip collector."""

    def __init__(self, root_dir: Path | None = None) -> None:
        env_dir = os.environ.get("CONDUCTOR_COLLECTOR_DIR", "").strip()
        self.root_dir = Path(root_dir or env_dir or DEFAULT_COLLECTED_DIR)
        self.clips_dir = self.root_dir / "clips"
        self.index_path = self.root_dir / "index.json"
        self._lock = threading.Lock()
        self._records: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.index_path.is_file():
            self._records = []
            return
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                self._records = [r for r in data if isinstance(r, dict) and r.get("id")]
        except Exception:
            self._records = []

    def _save(self) -> None:
        self.root_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._records, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.index_path)

    def save_clip(
        self,
        label: str,
        raw_landmarks: np.ndarray,
        *,
        signer_id: str = "me",
    ) -> dict[str, Any]:
        clean_label = label.strip()
        clean_signer = signer_id.strip() or "me"
        if not clean_label:
            raise ValueError("กรุณาระบุชื่อคำที่ต้องการบันทึก")
        arr = np.asarray(raw_landmarks, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 162 or len(arr) < 3:
            raise ValueError("คลิปสั้นเกินไป กรุณาทำท่าให้นานขึ้นเล็กน้อย")
        hand_ratio = float(np.isfinite(arr[:, 36:]).any(axis=1).mean())
        if clean_label != BACKGROUND_LABEL and hand_ratio < 0.15:
            raise ValueError("มองไม่เห็นมือในคลิป กรุณายกมือให้อยู่ในเฟรมแล้วลองใหม่")

        clip_id = f"wc_{uuid.uuid4().hex[:12]}"
        safe_dir = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in clean_label)
        rel_path = Path("clips") / safe_dir / f"{clip_id}.npy"
        abs_path = self.root_dir / rel_path
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = abs_path.with_suffix(".npy.tmp")
        with tmp.open("wb") as fh:
            np.save(fh, arr, allow_pickle=False)
        os.replace(tmp, abs_path)

        rec = {
            "id": clip_id,
            "label": clean_label,
            "signer_id": clean_signer,
            "frames": int(len(arr)),
            "hand_ratio": round(hand_ratio, 3),
            "features_path": rel_path.as_posix(),
            "granularity": "isolated_word",
            "source": "webcam_collector",
            "training_eligible": True,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            self._records.append(rec)
            self._save()
            label_count = sum(1 for r in self._records if r["label"] == clean_label)
            total = len(self._records)
        return {**rec, "label_count": label_count, "total_clips": total}

    def delete_clip(self, clip_id: str) -> bool:
        with self._lock:
            target = next((r for r in self._records if r["id"] == clip_id), None)
            if target is None:
                return False
            self._records = [r for r in self._records if r["id"] != clip_id]
            self._save()
        fp = self.root_dir / str(target.get("features_path", ""))
        if fp.is_file():
            try:
                fp.unlink()
            except OSError:
                pass
        return True

    def status(self, target_per_word: int = 10) -> dict[str, Any]:
        with self._lock:
            recs = list(self._records)
        counts = Counter(r["label"] for r in recs)
        signers = sorted({str(r.get("signer_id") or "me") for r in recs})
        checklist = []
        seen_labels = set()
        for item in RECOMMENDED_DEMO_VOCAB:
            lbl = item["label"]
            seen_labels.add(lbl)
            checklist.append(
                {
                    **item,
                    "count": counts.get(lbl, 0),
                    "target": target_per_word,
                }
            )
        # Include any extra custom words recorded outside the preset checklist
        for lbl in sorted(counts):
            if lbl not in seen_labels:
                checklist.append(
                    {
                        "label": lbl,
                        "display": lbl,
                        "group": "คำเพิ่มเติม",
                        "count": counts[lbl],
                        "target": target_per_word,
                    }
                )
        ready_classes = sum(1 for c in counts.values() if c >= 3)
        recent = list(reversed(recs[-12:]))
        return {
            "total_clips": len(recs),
            "total_classes": len(counts),
            "ready_classes": ready_classes,
            "signers": signers,
            "target_per_word": target_per_word,
            "checklist": checklist,
            "recent_clips": recent,
            "can_export": ready_classes >= 2,
        }

    def export_colab_bundle(
        self,
        repo_root: Path,
        output_zip: Path | None = None,
        *,
        include_annerez: bool = True,
    ) -> dict[str, Any]:
        """Export a leakage-safe train/dev/test Colab fine-tuning ZIP bundle."""
        with self._lock:
            recs = list(self._records)

        by_label: dict[str, list[dict[str, Any]]] = {}
        for r in recs:
            fp = self.root_dir / str(r["features_path"])
            if fp.is_file():
                by_label.setdefault(r["label"], []).append(r)

        manifest_rows: list[dict[str, Any]] = []
        files_to_zip: list[tuple[Path, str]] = []

        # Deterministic stratified split per label (NEVER leak across splits before interpolation!)
        for lbl, items in sorted(by_label.items()):
            if len(items) < 2:
                continue
            n = len(items)
            n_test = max(1, n // 5) if n >= 5 else (1 if n >= 3 else 0)
            n_dev = max(1, n // 5) if n >= 4 else 0
            n_train = max(1, n - n_dev - n_test)
            for idx, r in enumerate(items):
                if idx < n_train:
                    sp = "train"
                elif idx < n_train + n_dev:
                    sp = "dev"
                else:
                    sp = "test"
                arc = f"data/webcam/{r['features_path']}"
                files_to_zip.append((self.root_dir / str(r["features_path"]), arc))
                manifest_rows.append(
                    {
                        "id": r["id"],
                        "label": lbl,
                        "signer_id": r.get("signer_id", "me"),
                        "split": sp,
                        "source": "webcam_collector",
                        "granularity": "isolated_word",
                        "training_eligible": True,
                        "features_path": arc,
                    }
                )

        # Optionally merge MIT Annerez clips for overlapping everyday words
        if include_annerez:
            ann_manifest = repo_root / "data" / "processed" / "everyday_words" / "annerez_words.jsonl"
            if ann_manifest.is_file():
                ann_root = ann_manifest.parent
                for line in ann_manifest.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    src_f = ann_root / str(r["features_path"])
                    if src_f.is_file():
                        arc = f"data/annerez/{r['features_path']}"
                        files_to_zip.append((src_f, arc))
                        manifest_rows.append({**r, "features_path": arc})

        if not manifest_rows:
            raise ValueError("ยังไม่มีคลิปที่เพียงพอสำหรับ Export (ต้องมีอย่างน้อย 2 คำ คำละ 2 คลิปขึ้นไป)")

        out_path = output_zip or (repo_root / "data" / "cloud_exports" / "custom_webcam_finetune_bundle.zip")
        out_path.parent.mkdir(parents=True, exist_ok=True)

        code_files = [
            "research/__init__.py",
            "research/manifest.py",
            "research/model.py",
            "research/kinematic_math.py",
            "research/sentence_encoder.py",
            "research/everyday_word_classifier.py",
        ]
        manifest_text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in manifest_rows)
        tmp = out_path.with_suffix(".zip.tmp")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for rel in code_files:
                src = repo_root / rel
                if src.is_file():
                    zf.write(src, arcname=rel)
            zf.writestr("manifest.jsonl", manifest_text)
            seen_arcs: set[str] = set()
            for src, arc in files_to_zip:
                if arc not in seen_arcs:
                    seen_arcs.add(arc)
                    zf.write(src, arcname=arc)
        os.replace(tmp, out_path)

        sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
        return {
            "zip_path": str(out_path),
            "bytes": int(out_path.stat().st_size),
            "sha256": sha,
            "total_clips": len(manifest_rows),
            "webcam_clips": sum(1 for r in manifest_rows if r.get("source") == "webcam_collector"),
            "classes": sorted({r["label"] for r in manifest_rows}),
        }
