"""The start-up question about interrupted recordings, and what each answer does."""

import json
from types import SimpleNamespace

import pytest

from app.helpers import recording_recovery as recovery
from app.ui.widgets.actions import recording_recovery_actions as actions


@pytest.fixture
def setup(tmp_path, monkeypatch):
    video = tmp_path / "temp_output_1.mp4"
    video.write_bytes(b"x")
    journal = recovery.RecordingJournal(
        video,
        media_path=str(tmp_path / "film.mp4"),
        output_path=str(tmp_path / "film_1.mp4"),
        start_time_sec=0,
        first_frame=0,
        fps=25,
    )
    header = {**json.loads(journal.path.read_text("utf-8")), "pid_started": 1.0}
    journal.path.write_text(json.dumps(header) + "\n", encoding="utf-8")
    state = SimpleNamespace(video=video, saved=[], recycled=[])
    monkeypatch.setattr(recovery, "recordings_dir", lambda: tmp_path)
    monkeypatch.setattr(recovery, "video_duration", lambda path: 65.0)
    monkeypatch.setattr(actions.misc_helpers, "is_ffmpeg_in_path", lambda: True)
    monkeypatch.setattr(actions, "recycle_path", state.recycled.append)
    monkeypatch.setattr(
        actions, "_Saver", lambda window: SimpleNamespace(start=state.saved.extend)
    )
    return state


@pytest.mark.parametrize("answer", ["save", "discard", "later"])
def test_each_answer(setup, monkeypatch, answer):
    monkeypatch.setattr(actions, "_ask", lambda *args: answer)
    actions.offer_interrupted_recordings(None)
    assert [r.video for r in setup.saved] == ([setup.video] if answer == "save" else [])
    assert setup.recycled == ([setup.video] if answer == "discard" else [])
    assert recovery.is_recoverable(setup.video) == (answer != "discard")


def test_a_failed_discard_keeps_the_recording(setup, monkeypatch):
    def fail(path):
        raise OSError("in use")

    monkeypatch.setattr(actions, "_ask", lambda *args: "discard")
    monkeypatch.setattr(actions, "recycle_path", fail)
    actions.offer_interrupted_recordings(None)
    assert recovery.is_recoverable(setup.video)


def test_the_question_says_when_the_sound_will_be_missing(setup, tmp_path):
    recording = recovery.find_interrupted()[0]
    assert "without sound" in actions._describe(recording, 65.0)[1]
    (tmp_path / "film.mp4").touch()
    details = actions._describe(recording, 65.0)[1]
    assert "without sound" not in details and "1 min 5 s" in details
