from unittest.mock import patch
from threading import Event
from time import sleep

import pytest
from fastapi.testclient import TestClient

from conductor.app import app


def frame(n: int) -> dict:
    return {"type": "frame", "sequence": n, "captured_at_ms": 1000 + n,
            "landmarks": {"pose": [], "face": [], "left_hand": [], "right_hand": []}}


def presentation(index: int) -> dict:
    return {"presented_frame_index": index, "media_time_ms": index * 30.5,
            "presented_at_ms": 100 + index * 30.5}


def assert_presentation(reply: dict, index: int | None, skipped: int | None = None) -> None:
    fields = presentation(index) if index is not None else dict.fromkeys(presentation(0))
    assert {key: reply[key] for key in fields} == fields
    assert reply["presentation_frames_skipped"] == skipped


def test_default_model_cannot_invent_translation():
    with patch.dict("os.environ", {"CONDUCTOR_ADAPTER": ""}), TestClient(app) as client:
        assert client.get("/api/status").json()["translation_available"] is False
        with client.websocket_connect("/ws/test-session") as socket:
            socket.send_json(frame(1))
            msg = socket.receive_json()
            assert msg["status"] == "unavailable"
            assert msg["terminal"] is False
            assert_presentation(msg, None)
            assert "ยังไม่มีโมเดล" in msg["text"]
            socket.send_json({"type": "end"})
            final = socket.receive_json()
            assert final["status"] == "unavailable"
            assert final["terminal"] is True
            assert_presentation(final, None)
            assert final["revision"] > msg["revision"]


def test_unavailable_model_does_not_repeat_warning_for_every_frame():
    with patch.dict("os.environ", {"CONDUCTOR_ADAPTER": ""}), TestClient(app) as client:
        with client.websocket_connect("/ws/warning-test") as socket:
            socket.send_json(frame(1))
            initial = socket.receive_json()
            assert initial["status"] == "unavailable"
            sleep(0.6)  # exceed the normal partial-emission interval
            socket.send_json(frame(2))
            socket.send_json({"type": "end"})
            final = socket.receive_json()
            assert final["status"] == "unavailable"
            assert final["revision"] == initial["revision"] + 1
            assert final["sequence"] == 2


def test_adapter_receives_only_frames_and_returns_revisable_results():
    class Stub:
        def __init__(self):
            self.frames = []

        def push(self, value):
            self.frames.append(value)
            return "ร่าง"

        def finish(self):
            return "ยืนยัน"

    adapter = Stub()
    with patch("conductor.app.create_adapter", return_value=adapter), TestClient(app) as client:
        with client.websocket_connect("/ws/session-1") as socket:
            socket.send_json(frame(1))
            partial = socket.receive_json()
            assert partial["status"] == "partial"
            assert partial["text"] == "ร่าง"
            assert partial["captured_at_ms"] == 1001
            socket.send_json({"type": "end"})
            final = socket.receive_json()
            assert final["status"] == "final"
            assert final["text"] == "ยืนยัน"
            assert final["revision"] == partial["revision"] + 1
    assert [item["sequence"] for item in adapter.frames] == [1]


def test_speech_is_optional():
    with patch("conductor.speech.available", return_value=False), TestClient(app) as client:
        assert client.post("/api/transcribe", files={"audio": ("audio.webm", b"x", "audio/webm")}).status_code == 503


def test_slow_model_keeps_latest_frame_and_flushes_before_end():
    started, release = Event(), Event()

    class SlowAdapter:
        def __init__(self):
            self.sequences = []

        def push(self, value):
            self.sequences.append(value["sequence"])
            if value["sequence"] == 1:
                started.set()
                assert release.wait(3)
            return "ร่าง"

        def finish(self):
            return "ยืนยัน"

    adapter = SlowAdapter()
    with patch("conductor.app.create_adapter", return_value=adapter), TestClient(app) as client:
        with client.websocket_connect("/ws/session-2") as socket:
            socket.send_json(frame(1) | presentation(2))
            assert started.wait(2)
            socket.send_json(frame(2) | presentation(5))
            socket.send_json(frame(2) | presentation(100))  # stale frames must not advance presentation tracking
            socket.send_json(frame(3) | presentation(6))
            socket.send_json({"type": "end"})
            sleep(0.1)  # allow the receive loop to queue frames while push is blocked
            release.set()
            messages = []
            while not messages or messages[-1]["status"] != "final":
                messages.append(socket.receive_json())
    assert adapter.sequences == [1, 3]
    assert_presentation(messages[0], 2, 2)
    assert messages[-1]["sequence"] == 3
    assert messages[-1]["dropped_frames"] == 1
    assert messages[-1]["terminal"] is True
    assert_presentation(messages[-1], 6, 4)
    assert [item["revision"] for item in messages] == list(range(1, len(messages) + 1))


@pytest.mark.parametrize("invalid", [
    {"presented_frame_index": 3},
    presentation(3) | {"presented_frame_index": True},
    presentation(3) | {"media_time_ms": -1},
    presentation(3) | {"presented_frame_index": 2},
    presentation(3) | {"media_time_ms": 0},
    presentation(3) | {"presented_at_ms": 0},
])
def test_invalid_presentation_does_not_discard_landmarks(invalid):
    with patch.dict("os.environ", {"CONDUCTOR_ADAPTER": ""}), TestClient(app) as client:
        with client.websocket_connect("/ws/optional-presentation") as socket:
            socket.send_json(frame(1) | presentation(2))
            assert_presentation(socket.receive_json(), 2, 2)
            socket.send_json(frame(2) | invalid)
            socket.send_json({"type": "end"})
            final = socket.receive_json()
            assert final["sequence"] == 2
            assert_presentation(final, None)


def test_adapter_error_is_terminal():
    class BrokenAdapter:
        def push(self, value):
            raise RuntimeError("inference failed")

    with patch("conductor.app.create_adapter", return_value=BrokenAdapter()), TestClient(app) as client:
        with client.websocket_connect("/ws/adapter-error") as socket:
            socket.send_json(frame(1))
            event = socket.receive_json()
            assert event["status"] == "unavailable"
            assert event["terminal"] is True
