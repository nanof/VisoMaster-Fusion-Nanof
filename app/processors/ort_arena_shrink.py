"""One-shot ONNX Runtime CUDA arena shrink, charged per session per request."""

from __future__ import annotations

import threading
from typing import Any, Callable


class OrtArenaShrink:
    """Tracks which sessions still owe a ``enable_memory_arena_shrinkage`` run.

    ONNX Runtime keeps freed CUDA blocks in each session's arena. A recording
    starts new worker threads, so that memory is unused until the next run of
    the same session is asked to give it back. Passing ``None`` as RunOptions
    is not valid, so callers must omit the argument when this returns None.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.generation = 0
        self._paid: dict[int, int] = {}
        self._options: Any = None
        self._gpu_id: int | None = None

    def request(self, *, enabled: bool) -> None:
        if not enabled:
            return
        with self._lock:
            self.generation += 1
            self._paid.clear()

    def take_options(
        self,
        session: Any,
        *,
        gpu_id: int,
        make_options: Callable[[int], Any],
    ) -> Any:
        """RunOptions for this session, or None when nothing is owed."""
        if self.generation == 0:
            return None
        session_id = id(session)
        with self._lock:
            generation = self.generation
            if generation == 0 or self._paid.get(session_id) == generation:
                return None
            self._paid[session_id] = generation
            gpu_id = int(gpu_id)
            if self._options is None or self._gpu_id != gpu_id:
                self._options = make_options(gpu_id)
                self._gpu_id = gpu_id
            return self._options
