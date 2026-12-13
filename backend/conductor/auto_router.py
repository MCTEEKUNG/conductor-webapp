"""Kinematic Auto-Router: detects continuous sentences vs paused word-by-word signing.

Purely analyzes 162-dim landmark kinematics (hand presence, shoulder-normalized
hand speed, pause intervals, and motion peaks) to choose between:
- ``single_word``: one short isolated sign -> Word Classifier + Few-Shot Bank.
- ``word_sequence``: multiple signs separated by resting pauses (>= 450 ms) ->
  classify each burst with Word Classifier + Few-Shot Bank, then compose into
  natural Thai with the TSL-grammar OpenAI refiner.
- ``sentence_model``: one long continuous multi-word signing burst (>= 3.6 s
  with >= 4 distinct motion peaks) -> HandGroundedSentenceMT5 V2.1.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SigningBurst:
    start_idx: int
    end_idx: int  # exclusive
    start_ms: float
    end_ms: float
    duration_ms: float
    motion_peaks: int
    mean_speed: float


def _shoulder_scale(raw: np.ndarray) -> float:
    l_sh = raw[:, 0:3]
    r_sh = raw[:, 3:6]
    ok = np.all(np.isfinite(l_sh), axis=-1) & np.all(np.isfinite(r_sh), axis=-1)
    if np.any(ok):
        d = np.linalg.norm(l_sh[ok] - r_sh[ok], axis=-1)
        med = float(np.median(d))
        if np.isfinite(med) and med > 0.05:
            return float(np.clip(med, 0.05, 2.0))
    return 0.25


def compute_hand_kinematics(
    raw: np.ndarray,
    timestamps_ms: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(hands_visible [T], norm_speed_per_sec [T])``."""
    arr = np.asarray(raw, dtype=np.float32)
    ts = np.asarray(timestamps_ms, dtype=np.float64)
    t_len = len(arr)
    if t_len == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float32)

    hands = arr[:, 36:162].reshape(t_len, 42, 3)
    pts_ok = np.all(np.isfinite(hands), axis=-1)  # [T, 42]
    hands_visible = np.any(pts_ok, axis=-1)
    scale = _shoulder_scale(arr)

    speed = np.zeros(t_len, dtype=np.float32)
    for t in range(1, t_len):
        both = pts_ok[t] & pts_ok[t - 1]
        if not np.any(both):
            continue
        dt_s = max(0.02, (ts[t] - ts[t - 1]) / 1000.0)
        disp = np.linalg.norm(hands[t, both] - hands[t - 1, both], axis=-1)
        speed[t] = float(np.mean(disp) / scale / dt_s)

    # Light 3-frame moving average to suppress single-frame jitter
    if t_len >= 3:
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
        speed = np.convolve(speed, kernel, mode="same").astype(np.float32)
    return hands_visible, speed


def _count_motion_peaks(
    speed: np.ndarray,
    timestamps_ms: np.ndarray,
    *,
    peak_threshold: float = 0.22,
    min_peak_gap_ms: float = 420.0,
) -> int:
    if len(speed) < 3:
        return 1 if (len(speed) and float(np.max(speed)) >= peak_threshold) else 0
    peaks = 0
    last_peak_ms = -1e9
    for i in range(1, len(speed) - 1):
        if speed[i] >= peak_threshold and speed[i] >= speed[i - 1] and speed[i] >= speed[i + 1]:
            if timestamps_ms[i] - last_peak_ms >= min_peak_gap_ms:
                peaks += 1
                last_peak_ms = float(timestamps_ms[i])
    if peaks == 0 and float(np.max(speed)) >= peak_threshold:
        return 1
    return peaks


def analyze_signing_cadence(
    raw: np.ndarray,
    timestamps_ms: np.ndarray,
    *,
    rest_speed_threshold: float = 0.14,
    pause_ms: float = 450.0,
    min_burst_ms: float = 220.0,
    min_burst_frames: int = 3,
    continuous_sentence_ms: float = 3600.0,
    continuous_min_peaks: int = 4,
    sentence_model_available: bool = True,
) -> dict[str, Any]:
    """Segment landmarks into signing bursts and decide the optimal translation route."""
    t_len = len(raw)
    if t_len < min_burst_frames:
        return {
            "route": "no_hands",
            "reason": "too_few_frames",
            "bursts": [],
            "total_duration_ms": 0.0,
        }

    ts = np.asarray(timestamps_ms, dtype=np.float64)
    if len(ts) != t_len or ts[-1] <= ts[0]:
        ts = np.arange(t_len, dtype=np.float64) * 100.0

    hands_visible, speed = compute_hand_kinematics(raw, ts)
    if not np.any(hands_visible):
        return {
            "route": "no_hands",
            "reason": "no_visible_hands",
            "bursts": [],
            "total_duration_ms": round(float(ts[-1] - ts[0]), 1),
        }

    # A frame is active when hands are visible and moving above rest threshold.
    # For very static held signs (where hands stay visible without fast motion),
    # fall back to hands_visible if no frames exceed rest_speed_threshold.
    active = hands_visible & (speed >= rest_speed_threshold)
    if not np.any(active):
        active = hands_visible.copy()

    # Bridge brief inactive gaps (< pause_ms) inside the same sign burst
    i = 0
    while i < t_len:
        if active[i]:
            i += 1
            continue
        j = i
        while j < t_len and not active[j]:
            j += 1
        if i > 0 and j < t_len:
            gap_ms = float(ts[j] - ts[i - 1])
            if gap_ms < pause_ms:
                active[i:j] = True
        i = j

    # Extract contiguous active bursts
    bursts: list[SigningBurst] = []
    i = 0
    while i < t_len:
        if not active[i]:
            i += 1
            continue
        j = i
        while j < t_len and active[j]:
            j += 1
        # Expand 1 frame on each side if hands are visible to keep onset/offset handshape
        s_idx = max(0, i - 1) if (i > 0 and hands_visible[i - 1]) else i
        e_idx = min(t_len, j + 1) if (j < t_len and hands_visible[j]) else j
        dur_ms = float(ts[e_idx - 1] - ts[s_idx])
        if (e_idx - s_idx) >= min_burst_frames and dur_ms >= min_burst_ms:
            b_speed = speed[s_idx:e_idx]
            b_ts = ts[s_idx:e_idx]
            peaks = _count_motion_peaks(b_speed, b_ts)
            bursts.append(
                SigningBurst(
                    start_idx=s_idx,
                    end_idx=e_idx,
                    start_ms=round(float(ts[s_idx]), 1),
                    end_ms=round(float(ts[e_idx - 1]), 1),
                    duration_ms=round(dur_ms, 1),
                    motion_peaks=peaks,
                    mean_speed=round(float(np.mean(b_speed)), 4),
                )
            )
        i = j

    total_dur = round(float(ts[-1] - ts[0]), 1)
    if not bursts:
        # Hands were visible but moved very gently -> treat entire visible clip as one single word
        vis_idx = np.flatnonzero(hands_visible)
        s_idx, e_idx = int(vis_idx[0]), int(vis_idx[-1]) + 1
        if (e_idx - s_idx) >= min_burst_frames:
            bursts.append(
                SigningBurst(
                    start_idx=s_idx,
                    end_idx=e_idx,
                    start_ms=round(float(ts[s_idx]), 1),
                    end_ms=round(float(ts[e_idx - 1]), 1),
                    duration_ms=round(float(ts[e_idx - 1] - ts[s_idx]), 1),
                    motion_peaks=1,
                    mean_speed=round(float(np.mean(speed[s_idx:e_idx])), 4),
                )
            )
        else:
            return {"route": "no_hands", "reason": "burst_too_short", "bursts": [], "total_duration_ms": total_dur}

    hand_visible_ratio = float(np.mean(hands_visible)) if t_len > 0 else 0.0
    if len(bursts) >= 2:
        max_gap_ms = max(
            bursts[idx + 1].start_ms - bursts[idx].end_ms for idx in range(len(bursts) - 1)
        )
        span_ms = bursts[-1].end_ms - bursts[0].start_ms
        total_peaks = sum(b.motion_peaks for b in bursts)
        # Continuous multi-word sentence with brief mid-sentence breath pauses (<850ms)
        # and hands continuously present (>=85%) should route to sentence_model rather
        # than being chopped into isolated words.
        if (
            sentence_model_available
            and hand_visible_ratio >= 0.85
            and span_ms >= continuous_sentence_ms
            and max_gap_ms < 850.0
            and total_peaks >= continuous_min_peaks
        ):
            route = "sentence_model"
            reason = (
                f"continuous_sentence_bridged_{int(span_ms)}ms_"
                f"{total_peaks}_peaks_gap_{int(max_gap_ms)}ms"
            )
        else:
            route = "word_sequence"
            reason = f"detected_{len(bursts)}_paused_word_bursts"
    else:
        b = bursts[0]
        if (
            sentence_model_available
            and b.duration_ms >= continuous_sentence_ms
            and b.motion_peaks >= continuous_min_peaks
        ):
            route = "sentence_model"
            reason = f"continuous_signing_{int(b.duration_ms)}ms_{b.motion_peaks}_peaks"
        else:
            route = "single_word"
            reason = f"single_burst_{int(b.duration_ms)}ms_{b.motion_peaks}_peaks"

    return {
        "route": route,
        "reason": reason,
        "total_duration_ms": total_dur,
        "bursts": [
            {
                "start_idx": b.start_idx,
                "end_idx": b.end_idx,
                "start_ms": b.start_ms,
                "end_ms": b.end_ms,
                "duration_ms": b.duration_ms,
                "motion_peaks": b.motion_peaks,
                "mean_speed": b.mean_speed,
            }
            for b in bursts
        ],
    }
