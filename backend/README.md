# Conductor backend

Run from this directory: `pip install -r requirements.txt`, then
`uvicorn conductor.app:app --host 127.0.0.1 --port 18080`.
The default service has **no trained sign-language model** and reports that
fact rather than generating a translation. No video or audio is saved.

To enable a trained research model, install its dependencies separately and
set `CONDUCTOR_ADAPTER=package.module:factory`. The factory creates a fresh
session object with `push(frame) -> str | None` and `finish() -> str | None`.
`push` only receives already-captured frames in sequence order; a returned
string is an editable partial, while `finish` supplies the committed result.
The adapter must reject missing or incompatible model weights. The service
retains only the newest pending frame, reports dropped frames, and never uses
frames from the future. Empty results are reported as unavailable.

Frame messages may include `presented_frame_index`, `media_time_ms`, and
`presented_at_ms`. Translation replies echo the reference frame’s verified
values and `presentation_frames_skipped`, counted at ingress before queue
replacement. `dropped_frames` counts server queue replacements. A reply with
`terminal: true` ends the session, including an `unavailable` reply after the
end request. `presented_at_ms` belongs to the browser clock.

For optional Thai speech input, install `faster-whisper` and call the speech
endpoint. The first actual request may download Whisper model weights; set
`CONDUCTOR_WHISPER_MODEL` to use an existing local model directory. Audio is
kept in memory for that request and is not retained by this application.
For network safety this prototype binds to localhost by default.

## Experimental landmark model

The exported TSL-51 checkpoint can be exercised with the research adapter.
Place the trusted export `checkpoint.pt` and its `tokenizer/` folder together
on the machine running the backend, install the research dependencies, and
start the service from the repository root in PowerShell:

```powershell
python -m pip install -r research/requirements.txt
python -m pip install "transformers==4.57.6"
python -m pip install -r backend/requirements.txt
$env:PYTHONPATH = "$PWD;$PWD\backend"
$env:CONDUCTOR_CHECKPOINT = "C:\path\to\export\checkpoint.pt"
$env:CONDUCTOR_ADAPTER = "research.adapter:create_adapter"
python -m uvicorn conductor.app:app --host 127.0.0.1 --port 18080
```

Use only trusted checkpoints: PyTorch deserialization can execute code. The
recorded TSL-51 checkpoints were produced with Transformers 4.57.6. The loader
rejects a reconstructed model config that differs from the saved config:
another version can silently change weight tying even when strict weight loading
appears to succeed. The version pin makes the recorded checkpoint reproducible;
it does not establish the quality of its predictions.

The adapter returns no partial text; it produces a result only when the user ends
the camera segment. It preserves received frame order, rejects a repeated or
older sequence and a timestamp that moves backwards, and bounds its history.
For ordinary segments its evenly spaced frame selection matches the trainer's
index-based selection. Much longer segments are thinned incrementally before
that selection, so their sampling is approximate and fast motions may be lost.
Dropped frames and irregular capture intervals also change the input. Hand
identity, mirroring and real-world latency need separate validation.

The trained TSL-51 model uses weak glosses, including examples with unknown
signer identities. A checkpoint with `experimental_unreviewed=false` does
not prove that labels are expert-verified, that unseen signers are supported,
or that its output is appropriate for real conversations. Treat this as a
research prototype and assess it with held-out users before practical use.
The adapter refuses a checkpoint with a missing, non-boolean, or true
`experimental_unreviewed` value; a legacy checkpoint without that provenance
cannot be enabled for this prototype merely by defaulting the flag to false.

Run tests with `python -m pytest tests` after installing `pytest` and `httpx`.
