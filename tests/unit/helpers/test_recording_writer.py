"""Recorded frames reach FFmpeg in order, whole, and without holding the caller."""

import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from app.helpers.recording_writer import (
    MAX_PENDING_FRAMES,
    RecordingWriter,
    wait_while_working,
)


class _Process:
    """FFmpeg whose stdin can be held back, fail, or be killed during a write."""

    def __init__(self, fail_on=()):
        self.received: list[bytes] = []
        self.killed = threading.Event()
        self.open = threading.Event()
        self.open.set()
        self.writing = threading.Event()
        self.fail_on = set(fail_on)
        self.stdin = self
        self.writes = 0

    def write(self, data) -> None:
        self.writing.set()
        while not self.open.wait(0.005):
            if self.killed.is_set():
                break
        if self.killed.is_set():
            raise BrokenPipeError("killed")
        self.writes += 1
        if self.writes in self.fail_on:
            raise OSError("write failed")
        self.received.append(bytes(memoryview(data).cast("B")))

    def kill(self) -> None:
        self.killed.set()


def _frame(value: int) -> np.ndarray:
    return np.full((4, 6, 3), value, np.uint8)


def _submit(writer: RecordingWriter, value: int) -> None:
    deadline = time.monotonic() + 5
    while writer.full:
        assert time.monotonic() < deadline
        time.sleep(0.001)
    writer.submit(value, lambda: _frame(value))


def test_every_frame_is_written_in_order_before_finish_returns():
    process = _Process()
    writer = RecordingWriter(process)
    for value in range(30):
        _submit(writer, value)
    assert writer.finish()
    assert process.received == [_frame(value).tobytes() for value in range(30)]
    assert (writer.frames_written, writer.last_frame_number) == (30, 29)


def test_a_frame_that_is_not_contiguous_is_written_as_seen():
    process = _Process()
    writer = RecordingWriter(process)
    frame = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)[:, :, ::-1]
    writer.submit(1, lambda: frame)
    writer.finish()
    assert process.received == [frame.tobytes()]


def test_a_slow_encoder_fills_the_queue_without_holding_the_caller():
    process = _Process()
    process.open.clear()
    writer = RecordingWriter(process)
    writer.submit(0, lambda: _frame(0))
    assert process.writing.wait(5)
    for value in range(1, MAX_PENDING_FRAMES + 1):
        assert not writer.full
        writer.submit(value, lambda value=value: _frame(value))
    assert writer.full
    process.open.set()
    assert writer.finish()
    assert len(process.received) == MAX_PENDING_FRAMES + 1


def test_finish_waits_for_an_encoder_that_is_slow_but_advances():
    class Slow(_Process):
        def write(self, data):
            time.sleep(0.1)
            super().write(data)

    process = Slow()
    writer = RecordingWriter(process)
    for value in range(MAX_PENDING_FRAMES):
        writer.submit(value, lambda value=value: _frame(value))
    assert writer.finish(stall_timeout=0.25)  # Shorter than all the writes together.
    assert len(process.received) == MAX_PENDING_FRAMES
    assert not process.killed.is_set()


@pytest.mark.parametrize("discard", [False, True])
def test_a_hung_encoder_is_killed(discard):
    process = _Process()
    process.open.clear()
    writer = RecordingWriter(process)
    for value in range(3):
        writer.submit(value, lambda value=value: _frame(value))
    assert process.writing.wait(5)
    assert not writer.finish(discard=discard, stall_timeout=0.1)
    assert process.killed.is_set()
    assert not writer._thread.is_alive()
    assert writer.frames_written == 0


def test_discard_drops_what_is_still_waiting():
    process = _Process()
    process.open.clear()
    writer = RecordingWriter(process)
    for value in range(4):
        writer.submit(value, lambda value=value: _frame(value))
    assert process.writing.wait(5)
    threading.Timer(0.05, process.open.set).start()
    assert writer.finish(discard=True)
    assert process.received == [_frame(0).tobytes()]


def test_a_frame_that_fails_is_not_counted_and_the_rest_go_on(capsys):
    process = _Process(fail_on={2})
    writer = RecordingWriter(process, "segment 3")

    def broken():
        raise ValueError("cannot resize")

    for value in range(3):
        writer.submit(value, lambda value=value: _frame(value))
    writer.submit(3, broken)
    assert writer.finish()
    assert (writer.frames_written, writer.last_frame_number) == (2, 2)
    out = capsys.readouterr().out
    assert "frame 1 to FFmpeg stdin during segment 3: write failed" in out
    assert "cannot resize" in out


def _python(code: str) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", code])


_WORK = "import time; end = time.time() + 2.5\nwhile time.time() < end: pass"


def test_an_encoder_that_works_for_longer_than_the_limit_is_waited_for():
    process = _python(_WORK)
    wait_while_working(process, stall_timeout=1.0)
    assert process.returncode == 0


def test_the_work_of_an_encoder_behind_a_launcher_counts():
    process = _python(
        f"import subprocess, sys; subprocess.run([sys.executable, '-c', {_WORK!r}])"
    )
    wait_while_working(process, stall_timeout=1.0)
    assert process.returncode == 0


def test_an_encoder_that_does_nothing_is_given_up():
    process = _python("import time; time.sleep(60)")
    try:
        started = time.monotonic()
        with pytest.raises(subprocess.TimeoutExpired):
            wait_while_working(process, stall_timeout=1.0)
        assert time.monotonic() - started < 10
    finally:
        process.kill()
        process.wait()


def test_an_encoder_that_has_already_ended_needs_no_wait():
    process = _python("")
    process.wait()
    wait_while_working(process, stall_timeout=1.0)
