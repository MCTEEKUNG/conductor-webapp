from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
import re
import sys
import time
from contextlib import suppress
from typing import Any, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import auto_router, dataset_collector, refiner, sentence_collector, speech
from .grounding import grounding_check
from .adapters import UnavailableAdapter, create_adapter

log = logging.getLogger(__name__)
app = FastAPI(title="Conductor research prototype")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST", "DELETE"], allow_headers=["*"],
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _load_local_dotenv() -> None:
    """Load key=value pairs from repo-root .env without overriding existing env vars."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return
    env_file = _REPO_ROOT / ".env"
    if not env_file.is_file():
        return
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_local_dotenv()

_SIGN_BANK: Any | None = None
_SIGN_BANK_PATH: str | None = None
_COLLECTOR: Any | None = None
_COLLECTOR_DIR: str | None = None
_WORD_MODEL_CACHE: tuple[str, Any, list[str]] | None = None
_GLOSS_CTC_CACHE: tuple[str, Any, list[str]] | None = None


def get_collector() -> dataset_collector.WebcamDatasetCollector:
    global _COLLECTOR, _COLLECTOR_DIR
    target = os.environ.get("CONDUCTOR_COLLECTOR_DIR", "").strip()
    if _COLLECTOR is None or _COLLECTOR_DIR != target:
        _COLLECTOR = dataset_collector.WebcamDatasetCollector(Path(target) if target else None)
        _COLLECTOR_DIR = target
    return _COLLECTOR


def get_gloss_ctc_model() -> tuple[Any, list[str]] | None:
    """Load and cache the 2-stage NECTEC Sign-to-Gloss CTC model if present."""
    global _GLOSS_CTC_CACHE
    env_path = os.environ.get("CONDUCTOR_GLOSS_CTC_CHECKPOINT", "").strip()
    if env_path:
        ckpt: Path | None = Path(env_path)
    else:
        default_path = _REPO_ROOT / "runs" / "gloss_ctc_nectec_v1" / "best.pt"
        ckpt = default_path if default_path.is_file() else None
    if ckpt is None or not ckpt.is_file():
        return None
    resolved = str(ckpt.resolve())
    if _GLOSS_CTC_CACHE is None or _GLOSS_CTC_CACHE[0] != resolved:
        from research.gloss_ctc_sentence import load_gloss_ctc_checkpoint

        model, vocab, _ = load_gloss_ctc_checkpoint(ckpt, device="cpu")
        _GLOSS_CTC_CACHE = (resolved, model, vocab)
    return _GLOSS_CTC_CACHE[1], _GLOSS_CTC_CACHE[2]


def get_sign_bank() -> Any:
    """Return a cached FewShotSignBank (re-instantiates if CONDUCTOR_SIGN_BANK_PATH changes)."""
    global _SIGN_BANK, _SIGN_BANK_PATH
    from research.sentence_v2_adapter import FewShotSignBank

    target = os.environ.get("CONDUCTOR_SIGN_BANK_PATH", "").strip()
    if _SIGN_BANK is None or _SIGN_BANK_PATH != target:
        _SIGN_BANK = FewShotSignBank(Path(target) if target else None)
        _SIGN_BANK_PATH = target
    return _SIGN_BANK


def get_word_classifier() -> tuple[Any, list[str]] | None:
    """Load and cache the dedicated Everyday Word Classifier if present."""
    global _WORD_MODEL_CACHE
    env_path = os.environ.get("CONDUCTOR_WORD_CHECKPOINT", "").strip()
    if env_path:
        ckpt: Path | None = Path(env_path)
    else:
        candidates = (
            _REPO_ROOT / "runs" / "everyday_word_classifier_v3" / "best.pt",
            _REPO_ROOT / "runs" / "everyday_word_classifier_v2_130w" / "best.pt",
            _REPO_ROOT / "runs" / "everyday_word_classifier_v1" / "best.pt",
        )
        ckpt = next((p for p in candidates if p.is_file()), None)
    if ckpt is None or not ckpt.is_file():
        return None
    resolved = str(ckpt.resolve())
    if _WORD_MODEL_CACHE is None or _WORD_MODEL_CACHE[0] != resolved:
        from research.everyday_word_classifier import load_word_classifier

        model, labels, _ = load_word_classifier(ckpt, device="cpu")
        _WORD_MODEL_CACHE = (resolved, model, labels)
    return _WORD_MODEL_CACHE[1], _WORD_MODEL_CACHE[2]


class EnrollRequest(BaseModel):
    label: str = Field(min_length=1, max_length=80)
    frames: list[dict[str, Any]] = Field(min_length=2, max_length=512)


class MatchRequest(BaseModel):
    frames: list[dict[str, Any]] = Field(min_length=2, max_length=512)
    top_k: int = Field(default=3, ge=1, le=10)


class RefineRequest(BaseModel):
    glosses: list[str] = Field(min_length=1, max_length=32)
    context: str | None = Field(default=None, max_length=500)


class CollectClipRequest(BaseModel):
    label: str = Field(min_length=1, max_length=80)
    signer_id: str = Field(default="me", min_length=1, max_length=40)
    frames: list[dict[str, Any]] = Field(min_length=3, max_length=512)


class AutoTranslateRequest(BaseModel):
    frames: list[dict[str, Any]] = Field(min_length=2, max_length=512)
    context: str | None = Field(default=None, max_length=500)
    top_k: int = Field(default=3, ge=1, le=5)
    min_confidence_pct: float = Field(default=35.0, ge=0.0, le=100.0)
    allow_sentence_model: bool = Field(default=True)
    mode_preference: Literal["auto", "word", "sentence"] = Field(default="auto")
    # Opt-in: re-run the sentence model with the hands masked and reject outputs that do not change.
    require_grounding: bool = Field(default=False)
    grounding_max_similarity: float = Field(default=90.0, ge=0.0, le=100.0)


class Frame(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)
    type: str
    sequence: int = Field(ge=0)
    captured_at_ms: float = Field(ge=0)
    landmarks: dict[str, list[dict[str, float]]] = Field(default_factory=dict)
    tracking_ms: float | None = Field(default=None, ge=0)


class Presentation(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    presented_frame_index: int = Field(ge=0)
    media_time_ms: float = Field(ge=0)
    presented_at_ms: float = Field(ge=0)


@app.get("/api/status")
def status() -> dict[str, Any]:
    # Configuration is not the same as a validated or loaded checkpoint.
    try:
        adapter = create_adapter()
        model_available = getattr(adapter, "available", True)
    except Exception:
        log.exception("Configured translation adapter could not load")
        model_available = False
    try:
        custom_sign_count = len(get_sign_bank().list_signs())
    except Exception:
        custom_sign_count = 0
    try:
        wc = get_word_classifier()
        word_model_vocab = len(wc[1]) if wc is not None else 0
    except Exception:
        word_model_vocab = 0
    return {
        "translation_available": model_available,
        "speech_available": speech.available(),
        "llm_available": refiner.available(),
        "custom_sign_count": custom_sign_count,
        "word_model_available": word_model_vocab > 0,
        "word_model_vocab_size": word_model_vocab,
    }


@app.get("/api/signs")
def list_signs() -> dict[str, Any]:
    wc = get_word_classifier()
    pretrained = list(wc[1]) if wc is not None else []
    return {
        "signs": get_sign_bank().list_signs(),
        "pretrained_words": pretrained,
    }


@app.post("/api/signs/enroll")
async def enroll_sign(payload: EnrollRequest) -> dict[str, Any]:
    from research.sentence_v2_adapter import frames_payload_to_array

    try:
        raw = frames_payload_to_array(payload.frames)
        result = await asyncio.to_thread(get_sign_bank().enroll, payload.label, raw)
        return result
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        log.exception("Custom sign enrollment failed")
        raise HTTPException(500, "บันทึกท่าไม่สำเร็จ กรุณาลองใหม่") from exc


@app.delete("/api/signs/{label}")
def delete_sign(label: str) -> dict[str, Any]:
    removed = get_sign_bank().delete(label)
    if not removed:
        raise HTTPException(404, "ไม่พบคำภาษามือนี้ในคลัง")
    return {"deleted": label}


@app.get("/api/collector/status")
def collector_status() -> dict[str, Any]:
    return get_collector().status()


@app.post("/api/collector/clip")
async def collector_save_clip(payload: CollectClipRequest) -> dict[str, Any]:
    from research.sentence_v2_adapter import frames_payload_to_array

    try:
        raw = frames_payload_to_array(payload.frames)
        return await asyncio.to_thread(
            get_collector().save_clip,
            payload.label,
            raw,
            signer_id=payload.signer_id,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.delete("/api/collector/clip/{clip_id}")
def collector_delete_clip(clip_id: str) -> dict[str, Any]:
    if not get_collector().delete_clip(clip_id):
        raise HTTPException(404, "ไม่พบคลิปนี้ในชุดฝึก")
    return {"deleted": clip_id}


@app.post("/api/collector/export")
async def collector_export() -> dict[str, Any]:
    try:
        return await asyncio.to_thread(get_collector().export_colab_bundle, _REPO_ROOT)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


_SENTENCE_COLLECTOR: Any | None = None
_SENTENCE_COLLECTOR_DIR: str | None = None


def get_sentence_collector() -> sentence_collector.SentenceDatasetCollector:
    global _SENTENCE_COLLECTOR, _SENTENCE_COLLECTOR_DIR
    target = os.environ.get("CONDUCTOR_SENTENCE_COLLECTOR_DIR", "").strip()
    if _SENTENCE_COLLECTOR is None or _SENTENCE_COLLECTOR_DIR != target:
        _SENTENCE_COLLECTOR = sentence_collector.SentenceDatasetCollector(Path(target) if target else None)
        _SENTENCE_COLLECTOR_DIR = target
    return _SENTENCE_COLLECTOR


class CollectSentenceRequest(BaseModel):
    gloss: str = Field(min_length=1, max_length=300)
    text: str = Field(default="", max_length=300)
    signer_id: str = Field(default="me", min_length=1, max_length=40)
    frames: list[dict[str, Any]] = Field(min_length=4, max_length=512)


@app.get("/api/sentence-collector/status")
def sentence_collector_status() -> dict[str, Any]:
    return get_sentence_collector().status()


@app.post("/api/sentence-collector/clip")
async def sentence_collector_save_clip(payload: CollectSentenceRequest) -> dict[str, Any]:
    from research.sentence_v2_adapter import frames_payload_to_array

    try:
        raw = frames_payload_to_array(payload.frames, max_frames=512)
        return await asyncio.to_thread(
            get_sentence_collector().save_clip, payload.gloss, raw, text=payload.text, signer_id=payload.signer_id
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.delete("/api/sentence-collector/clip/{clip_id}")
def sentence_collector_delete_clip(clip_id: str) -> dict[str, Any]:
    if not get_sentence_collector().delete_clip(clip_id):
        raise HTTPException(404, "ไม่พบคลิปประโยคนี้")
    return {"deleted": clip_id}


@app.post("/api/sentence-collector/export")
async def sentence_collector_export() -> dict[str, Any]:
    out = _REPO_ROOT / "data" / "cloud_exports" / "everyday_sentence_bundle.zip"
    try:
        return await asyncio.to_thread(get_sentence_collector().export_manifest_bundle, out)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/signs/match")
async def match_sign(payload: MatchRequest) -> dict[str, Any]:
    from research.everyday_word_classifier import predict_word_topk
    from research.sentence_v2_adapter import frames_payload_to_array

    started = time.monotonic()
    try:
        raw = frames_payload_to_array(payload.frames)
        bank_res = await asyncio.to_thread(get_sign_bank().match, raw, top_k=payload.top_k)
        combined: dict[str, dict[str, Any]] = {}
        hand_detected = bool(bank_res.get("hand_detected"))
        for m in bank_res.get("matches", []):
            item = dict(m, source="custom_bank")
            combined[item["label"]] = item

        wc = get_word_classifier()
        if wc is not None:
            w_model, w_labels = wc
            w_res = await asyncio.to_thread(
                predict_word_topk, w_model, w_labels, raw, top_k=payload.top_k, device="cpu"
            )
            hand_detected = hand_detected or bool(w_res.get("hand_detected"))
            for m in w_res.get("matches", []):
                prev = combined.get(m["label"])
                if prev is None or m["confidence_pct"] > prev["confidence_pct"]:
                    combined[m["label"]] = m

        ranked = sorted(combined.values(), key=lambda x: x["confidence_pct"], reverse=True)[: payload.top_k]
        return {
            "hand_detected": hand_detected,
            "matches": ranked,
            "using_word_model": wc is not None,
            "using_v2_encoder": bank_res.get("using_v2_encoder", False),
            "inference_ms": round((time.monotonic() - started) * 1000, 1),
        }
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        log.exception("Custom sign matching failed")
        raise HTTPException(500, "จับคู่ท่าไม่สำเร็จ กรุณาลองใหม่") from exc


@app.post("/api/refine")
async def refine_sentence(payload: RefineRequest) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(
            refiner.refine_glosses,
            payload.glosses,
            context=payload.context,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


def _match_clip_combined(raw: Any, top_k: int = 3) -> dict[str, Any]:
    from research.everyday_word_classifier import predict_word_topk

    bank_res = get_sign_bank().match(raw, top_k=top_k)
    combined: dict[str, dict[str, Any]] = {}
    hand_detected = bool(bank_res.get("hand_detected"))
    for m in bank_res.get("matches", []):
        item = dict(m, source="custom_bank")
        combined[item["label"]] = item

    wc = get_word_classifier()
    if wc is not None:
        w_model, w_labels = wc
        w_res = predict_word_topk(w_model, w_labels, raw, top_k=top_k, device="cpu")
        hand_detected = hand_detected or bool(w_res.get("hand_detected"))
        for m in w_res.get("matches", []):
            prev = combined.get(m["label"])
            if prev is None or m["confidence_pct"] > prev["confidence_pct"]:
                combined[m["label"]] = m

    ranked = sorted(combined.values(), key=lambda x: x["confidence_pct"], reverse=True)[:top_k]
    return {"hand_detected": hand_detected, "matches": ranked, "using_word_model": wc is not None}


def _run_sentence_clip(raw: Any, mask_hands: bool = False) -> str | None:
    from research.predict_sentence_v2 import predict_from_landmarks
    from research.sentence_v2_adapter import get_cached_v2_model, resolve_v2_checkpoint_path

    ckpt = resolve_v2_checkpoint_path()
    if ckpt is None:
        return None
    model, tokenizer, state = get_cached_v2_model(ckpt)
    dev = str(next(model.parameters()).device)
    return predict_from_landmarks(
        model,
        tokenizer,
        raw,
        max_frames=int(state.get("max_frames", 256)),
        num_beams=4,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3,
        device=dev,
        mask_hands=mask_hands,
    ) or None


@app.post("/api/auto-translate")
async def auto_translate(payload: AutoTranslateRequest) -> dict[str, Any]:
    """Automatically route continuous multi-word signing -> Sentence AI,
    and paused word-by-word / isolated signs -> Word Classifier + OpenAI Refiner.
    """
    import numpy as np
    from research.sentence_v2_adapter import frames_payload_to_array, resolve_v2_checkpoint_path

    started = time.monotonic()
    raw = frames_payload_to_array(payload.frames, max_frames=512)
    ts = np.array(
        [float(f.get("captured_at_ms", i * 100.0)) for i, f in enumerate(payload.frames[: len(raw)])],
        dtype=np.float64,
    )
    allow_sentence = payload.allow_sentence_model and payload.mode_preference != "word"
    sentence_ready = resolve_v2_checkpoint_path() is not None and allow_sentence
    cadence = auto_router.analyze_signing_cadence(
        raw, ts, sentence_model_available=sentence_ready
    )
    route = cadence["route"]
    if payload.mode_preference == "sentence" and route != "no_hands":
        if not sentence_ready:
            # Never fall back silently to the word classifier when the user asked for sentences.
            return {
                "route": "sentence_model_unavailable",
                "route_label": "ยังไม่มีโมเดลประโยคในเครื่องนี้",
                "ignored": True,
                "reason": "sentence_model_unavailable",
                "text": "",
                "glosses": [],
                "burst_matches": [],
                "bursts": cadence["bursts"],
                "inference_ms": round((time.monotonic() - started) * 1000, 1),
            }
        route = "sentence_model"
        cadence["reason"] = "user_forced_sentence_mode"

    def _ungrounded(grounding: dict[str, Any]) -> dict[str, Any]:
        return {
            "route": "ignored_ungrounded",
            "route_label": "แปลไม่ได้ (ผลไม่ขึ้นกับท่ามือ)",
            "ignored": True,
            "reason": "ungrounded_output",
            "text": "",
            "glosses": [],
            "grounding": grounding,
            "burst_matches": [],
            "bursts": cadence["bursts"],
            "inference_ms": round((time.monotonic() - started) * 1000, 1),
        }

    if route == "no_hands":
        return {
            "route": "no_hands",
            "route_label": "ไม่พบมือในภาพ",
            "ignored": True,
            "reason": cadence["reason"],
            "text": "",
            "glosses": [],
            "burst_matches": [],
            "bursts": cadence["bursts"],
            "inference_ms": round((time.monotonic() - started) * 1000, 1),
        }

    if route == "sentence_model":
        # Prefer 2-stage Sign-to-Gloss CTC + TSL-Grammar Refiner when trained & available!
        ctc = get_gloss_ctc_model()
        if ctc is not None:
            from research.gloss_ctc_sentence import predict_gloss_ctc

            ctc_model, ctc_vocab = ctc
            ctc_res = await asyncio.to_thread(predict_gloss_ctc, ctc_model, ctc_vocab, raw, device="cpu")
            ctc_glosses = ctc_res.get("glosses") or []
            if ctc_glosses:
                ctc_grounding: dict[str, Any] | None = None
                if payload.require_grounding:
                    masked_res = await asyncio.to_thread(
                        predict_gloss_ctc, ctc_model, ctc_vocab, raw, device="cpu", mask_hands=True
                    )
                    checked = grounding_check(
                        " ".join(ctc_glosses),
                        " ".join(masked_res.get("glosses") or []),
                        max_similarity=payload.grounding_max_similarity,
                    )
                    if not checked["grounded"]:
                        return _ungrounded(checked)
                    ctc_grounding = checked
                refined = await asyncio.to_thread(
                    refiner.refine_glosses, ctc_glosses, context=payload.context
                )
                return {
                    **({"grounding": ctc_grounding} if ctc_grounding else {}),
                    "route": "sentence_model",
                    "route_label": f"ประโยค 2-Stage (Gloss-CTC {len(ctc_glosses)} คำ + เรียบเรียง)",
                    "ignored": False,
                    "reason": cadence["reason"],
                    "text": refined["text"],
                    "llm_used": refined.get("llm_used", False),
                    "glosses": ctc_glosses,
                    "burst_matches": [],
                    "bursts": cadence["bursts"],
                    "inference_ms": round((time.monotonic() - started) * 1000, 1),
                }
            # Gloss-CTC saw no sign it knows. Do not fall back to the mT5 sentence model: on every
            # such clip it produced a memorised lesson sentence (chrF 0-8, RSI run 2 R4 evidence in
            # runs/rsi_20261202/grounding_gate_eval.json). Fail honestly instead.
            return {
                "route": "ignored_no_glosses",
                "route_label": "ยังจับคำจากท่ามือไม่ได้ ลองทำท่าอีกครั้ง",
                "ignored": True,
                "reason": "no_glosses_recognized",
                "text": "",
                "glosses": [],
                "burst_matches": [],
                "bursts": cadence["bursts"],
                "inference_ms": round((time.monotonic() - started) * 1000, 1),
            }
        text = await asyncio.to_thread(_run_sentence_clip, raw)
        grounding: dict[str, Any] | None = None
        if text and payload.require_grounding:
            masked_text = await asyncio.to_thread(_run_sentence_clip, raw, True)
            checked = grounding_check(
                text, masked_text or "", max_similarity=payload.grounding_max_similarity
            )
            if not checked["grounded"]:
                return _ungrounded(checked)
            grounding = checked
        return {
            **({"grounding": grounding} if grounding else {}),
            "route": "sentence_model",
            "route_label": (
                "โหมดประโยค (สื่อการสอน สสวท.)"
                if payload.mode_preference == "sentence"
                else "อัตโนมัติ → โหมดประโยคต่อเนื่อง (AI)"
            ),
            "ignored": False,
            "reason": cadence["reason"],
            "text": text or "",
            "glosses": [],
            "burst_matches": [],
            "bursts": cadence["bursts"],
            "inference_ms": round((time.monotonic() - started) * 1000, 1),
        }

    # Route: single_word OR word_sequence (classify every burst with Word Model + FewShot Bank)
    burst_matches: list[list[dict[str, Any]]] = []
    glosses: list[str] = []
    accepted_confidences: list[float] = []
    best_seen_conf = 0.0
    ood_rejected = False
    for b in cadence["bursts"]:
        sub = raw[b["start_idx"] : b["end_idx"]]
        res = await asyncio.to_thread(_match_clip_combined, sub, payload.top_k)
        matches = res["matches"]
        burst_matches.append(matches)
        if matches:
            top = matches[0]
            conf = float(top.get("confidence_pct", 0.0))
            best_seen_conf = max(best_seen_conf, conf)
            # OOD Entropy/Margin Gate: reject blurry out-of-vocabulary / sentence-fragment softmax spikes
            if top.get("source") == "word_model" and top.get("in_distribution") is False:
                ood_rejected = True
                continue
            # Confidence gate prevents phantom words during casual talking / resting hands
            threshold = max(payload.min_confidence_pct, 60.0) if top.get("source") == "custom_bank" else payload.min_confidence_pct
            if conf >= threshold:
                glosses.append(top["label"])
                accepted_confidences.append(conf)

    if not glosses:
        return {
            "route": "ignored_low_confidence",
            "route_label": "ไม่พบคำที่ตรงในคลัง (OOD)" if ood_rejected else "ไม่ชัด / ข้ามท่าพัก",
            "ignored": True,
            "reason": "ood_entropy_margin_gate" if ood_rejected else f"below_confidence_gate_{payload.min_confidence_pct:.0f}pct",
            "top_confidence_pct": round(best_seen_conf, 1),
            "text": "",
            "glosses": [],
            "burst_matches": burst_matches,
            "bursts": cadence["bursts"],
            "inference_ms": round((time.monotonic() - started) * 1000, 1),
        }

    if route == "word_sequence" and len(glosses) >= 2:
        refined = await asyncio.to_thread(
            refiner.refine_glosses, glosses, context=payload.context
        )
        return {
            "route": "word_sequence",
            "route_label": f"อัตโนมัติ → โหมดทีละคำ + เรียบเรียง ({len(glosses)} คำ)",
            "ignored": False,
            "reason": cadence["reason"],
            "top_confidence_pct": round(sum(accepted_confidences) / len(accepted_confidences), 1),
            "text": refined["text"],
            "llm_used": refined.get("llm_used", False),
            "model": refined.get("model"),
            "glosses": glosses,
            "burst_matches": burst_matches,
            "bursts": cadence["bursts"],
            "inference_ms": round((time.monotonic() - started) * 1000, 1),
        }

    # Single isolated word burst (or only 1 confident burst in sequence)
    return {
        "route": "single_word",
        "route_label": "อัตโนมัติ → โหมดทีละคำ (1 คำ)",
        "ignored": False,
        "reason": cadence["reason"],
        "top_confidence_pct": round(accepted_confidences[0], 1),
        "text": glosses[0],
        "glosses": glosses,
        "burst_matches": burst_matches,
        "bursts": cadence["bursts"],
        "inference_ms": round((time.monotonic() - started) * 1000, 1),
    }


@app.post("/api/transcribe")
async def transcribe(audio: UploadFile = File(...)) -> dict[str, str]:
    if not speech.available():
        raise HTTPException(503, "ยังไม่ได้ติดตั้งระบบถอดเสียง")
    data = await audio.read(10 * 1024 * 1024 + 1)
    if not data or len(data) > 10 * 1024 * 1024:
        raise HTTPException(413, "ไฟล์เสียงว่างหรือใหญ่เกิน 10 MB")
    try:
        text = await asyncio.to_thread(speech.transcribe, data)
    except Exception:
        log.exception("Speech transcription failed")
        raise HTTPException(503, "ถอดเสียงไม่สำเร็จ กรุณาลองใหม่หรือพิมพ์ข้อความ")
    finally:
        await audio.close()
    return {"text": text}


@app.websocket("/ws/{session_id}")
async def stream(websocket: WebSocket, session_id: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", session_id):
        await websocket.close(code=1008)
        return
    await websocket.accept()
    try:
        adapter = await asyncio.to_thread(create_adapter)
    except Exception:
        log.exception("Could not initialise translation adapter")
        adapter = UnavailableAdapter()

    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=1)
    dropped = 0
    last_sequence = -1
    last_presentation: Presentation | None = None
    presentation_skipped = 0
    revision = 0
    segment = 1
    last_emitted = 0.0
    last_frame: dict[str, Any] = {"sequence": 0, "captured_at_ms": 0}

    async def emit(status: str, text: str, frame: dict[str, Any], *, terminal: bool = False) -> None:
        nonlocal revision
        revision += 1
        await websocket.send_json({
            "type": "translation", "session_id": session_id,
            "segment_id": str(segment), "revision": revision,
            "status": status, "text": text, "terminal": terminal,
            "sequence": frame["sequence"], "captured_at_ms": frame["captured_at_ms"],
            "processed_at_ms": time.time() * 1000, "dropped_frames": dropped,
            "tracking_ms": frame.get("tracking_ms"),
            "queue_ms": frame.get("queue_ms"), "inference_ms": frame.get("inference_ms"),
            "presented_frame_index": frame.get("presented_frame_index"),
            "media_time_ms": frame.get("media_time_ms"),
            "presented_at_ms": frame.get("presented_at_ms"),
            "presentation_frames_skipped": frame.get("presentation_frames_skipped"),
        })

    async def process() -> None:
        nonlocal last_frame, last_emitted
        unavailable_announced = False
        while True:
            item = await queue.get()
            try:
                if item["type"] == "end":
                    started_at = time.monotonic()
                    text = await asyncio.to_thread(adapter.finish)
                    last_frame["inference_ms"] = (time.monotonic() - started_at) * 1000
                    if not getattr(adapter, "available", True):
                        await emit("unavailable", "ยังไม่มีโมเดลแปลภาษามือพร้อมใช้งาน", last_frame, terminal=True)
                    elif text:
                        await emit("final", text, last_frame, terminal=True)
                    else:
                        await emit("unavailable", "แปลไม่ได้ กรุณาลองอีกครั้ง", last_frame, terminal=True)
                    return
                last_frame = item
                item["queue_ms"] = max(0, time.monotonic() * 1000 - item.pop("_queued_at_ms"))
                started_at = time.monotonic()
                text = await asyncio.to_thread(adapter.push, item)
                item["inference_ms"] = (time.monotonic() - started_at) * 1000
                now = time.monotonic()
                if now - last_emitted >= 0.5:
                    if not getattr(adapter, "available", True):
                        if not unavailable_announced:
                            await emit("unavailable", "ยังไม่มีโมเดลแปลภาษามือพร้อมใช้งาน", item)
                            unavailable_announced = True
                            last_emitted = now
                    elif text:
                        await emit("partial", text, item)
                        last_emitted = now
            except Exception:
                log.exception("Translation adapter failed")
                await emit("unavailable", "แปลไม่ได้ กรุณาลองอีกครั้ง", last_frame, terminal=True)
                return
            finally:
                queue.task_done()

    worker = asyncio.create_task(process())
    try:
        while not worker.done():
            incoming = await websocket.receive_json()
            if not isinstance(incoming, dict):
                continue
            if incoming.get("type") == "end":
                # Do not discard the last pending frame when finishing.
                await queue.put({"type": "end"})
                await worker
                break
            if incoming.get("type") != "frame":
                continue
            try:
                frame = Frame.model_validate(incoming).model_dump()
            except ValidationError:
                continue
            if frame["sequence"] <= last_sequence:
                continue
            last_sequence = frame["sequence"]
            if "presented_frame_index" in incoming:
                # Presentation telemetry is optional even when a client sends an invalid group.
                with suppress(ValidationError):
                    presentation = Presentation.model_validate(incoming)
                    if last_presentation is None or (
                        presentation.presented_frame_index > last_presentation.presented_frame_index
                        and presentation.media_time_ms >= last_presentation.media_time_ms
                        and presentation.presented_at_ms >= last_presentation.presented_at_ms
                    ):
                        previous_index = last_presentation.presented_frame_index if last_presentation else -1
                        presentation_skipped += presentation.presented_frame_index - previous_index - 1
                        last_presentation = presentation
                        frame.update(presentation.model_dump(), presentation_frames_skipped=presentation_skipped)
            if queue.full():
                queue.get_nowait()
                queue.task_done()
                dropped += 1
            frame["_queued_at_ms"] = time.monotonic() * 1000
            queue.put_nowait(frame)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        worker.cancel()
        with suppress(asyncio.CancelledError, RuntimeError):
            await worker
