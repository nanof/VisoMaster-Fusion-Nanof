"""Send recorded frames to FFmpeg from a thread of their own.

Handing a 4K frame to FFmpeg takes several milliseconds, and as long as the encoder
needs when it falls behind. Done on the GUI thread, that freezes the window.
"""

import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable

import numpy
import psutil

# Enough to ride out short encoder hiccups; a 4K frame takes about 25 MB.
MAX_PENDING_FRAMES = 4

# Processor time that proves that FFmpeg is still encoding.
_WORK_SEC = 0.1


def _cpu_seconds(process: psutil.Process) -> float:
    """Processor time of FFmpeg, also when *process* is a launcher that started it."""
    total = 0.0
    for one in (process, *process.children(recursive=True)):
        try:
            times = one.cpu_times()
        except psutil.Error:
            continue
        total += times.user + times.system
    return total


def wait_while_working(process: subprocess.Popen, stall_timeout: float = 60.0) -> None:
    """Wait for FFmpeg to end after closing its stdin, for as long as it encodes.

    A slow encoder still holds dozens of frames at that point, and killing it loses
    them. Raises subprocess.TimeoutExpired if it does nothing for *stall_timeout*.
    """
    worked = 0.0
    last_work = time.monotonic()
    while True:
        try:
            process.wait(timeout=min(1.0, stall_timeout))
            return
        except subprocess.TimeoutExpired:
            try:
                now_worked = _cpu_seconds(psutil.Process(process.pid))
            except psutil.Error:
                now_worked = worked  # Probably it has just ended.
            if now_worked - worked >= _WORK_SEC:
                worked, last_work = now_worked, time.monotonic()
            elif time.monotonic() - last_work >= stall_timeout:
                raise


class RecordingWriter:
    """Writes frames in the order they are submitted.

    ``submit``, ``full`` and ``finish`` belong to the thread that records. While the
    writer is alive nothing else may touch the stdin of the process: closing it during
    a write blocks until that write ends.
    """

    def __init__(self, process: subprocess.Popen, label: str = "recording"):
        self.frames_written = 0  # Read these two after finish().
        self.last_frame_number: int | None = None
        self._process = process
        self._label = label
        self._pending: deque[tuple[int, Callable[[], numpy.ndarray]]] = deque()
        self._changed = threading.Condition()
        self._finishing = False
        self._handled = 0
        self._thread = threading.Thread(
            target=self._run, name="RecordingWriter", daemon=True
        )
        self._thread.start()

    @property
    def full(self) -> bool:
        return len(self._pending) >= MAX_PENDING_FRAMES

    def submit(self, frame_number: int, get_frame: Callable[[], numpy.ndarray]) -> None:
        """Queue a frame. *get_frame* runs on the writer thread; check ``full`` first."""
        with self._changed:
            self._pending.append((frame_number, get_frame))
            self._changed.notify()

    def finish(self, *, discard: bool = False, stall_timeout: float = 60.0) -> bool:
        """Write what is pending, or drop it if *discard*, and end the thread.

        FFmpeg is killed if it takes no frame at all for *stall_timeout* seconds: a
        slow encoder is waited for, a hung one is not. Returns False in that case.
        """
        with self._changed:
            self._finishing = True
            if discard:
                self._pending.clear()
            self._changed.notify()
        while self._thread.is_alive():
            handled = self._handled
            self._thread.join(stall_timeout)
            if self._thread.is_alive() and self._handled == handled:
                print(f"[WARN] FFmpeg stopped taking frames during {self._label}.")
                with self._changed:
                    self._pending.clear()
                self._process.kill()  # Makes the blocked write fail.
                self._thread.join(5.0)
                return False
        return True

    def _run(self) -> None:
        while True:
            with self._changed:
                while not self._pending and not self._finishing:
                    self._changed.wait()
                if not self._pending:
                    return
                frame_number, get_frame = self._pending.popleft()
            # After an error the rest is still consumed, or the recording never ends.
            try:
                # The array itself, not tobytes(): that copy would hold the GIL.
                self._process.stdin.write(numpy.ascontiguousarray(get_frame()))
                self.frames_written += 1
                self.last_frame_number = frame_number
            except Exception as e:
                print(
                    f"[WARN] Error writing frame {frame_number} to FFmpeg stdin "
                    f"during {self._label}: {e}"
                )
            self._handled += 1
            del get_frame
