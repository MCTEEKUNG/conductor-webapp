"""Optional, lazy, in-memory speech transcription."""
from __future__ import annotations

from io import BytesIO
import importlib.util
import os
from threading import Lock

_model = None
_lock = Lock()


def available() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


def transcribe(audio: bytes) -> str:
    # Model loading, which may download weights, happens only on explicit use.
    global _model
    from faster_whisper import WhisperModel

    with _lock:
        if _model is None:
            _model = WhisperModel(
                os.environ.get("CONDUCTOR_WHISPER_MODEL", "small"),
                device="cpu", compute_type="int8",
            )
        segments, _ = _model.transcribe(BytesIO(audio), language="th", vad_filter=True)
        return "".join(segment.text for segment in segments).strip()
