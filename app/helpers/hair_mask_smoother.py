"""Motion-compensated smoothing of the target hair mask between frames.

Pool workers handle frames in parallel and finish them out of order, so the
history cannot live in a worker. This object is shared by all of them: the
detection thread announces each frame in order, every worker publishes the raw
hair mask of its faces as soon as it has it, and the smoothed mask of a face is
worked out on demand from the smoothed mask of the same face one frame earlier.

A worker only ever waits for earlier frames, which cannot deadlock, and only for
a limited time. Without a usable predecessor (first frame, cut, face just
appeared, timeout) the face keeps its raw mask.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from functools import lru_cache
from typing import Any, Callable, Optional

import cv2
import numpy as np

# Masks and grays are compared at this size (the aligned crop is 512).
SMOOTH_SIZE = 256
# Share of the previous mask kept where the picture has not changed.
HISTORY_WEIGHT = 0.65
# Largest gray difference (0-255) after motion compensation still taken as the
# same content. Elsewhere the current mask is used as it is.
MAX_GRAY_DIFF = 12
# Below this share of matching pixels the crop shows something else (a cut).
MIN_MATCHING_SHARE = 0.6
WAIT_SECONDS = 1.0


class HairFace:
    """Raw hair mask of one face in one frame, and its smoothed version."""

    def __init__(
        self,
        frame: "HairFrame",
        kps_5: np.ndarray,
        track_id: int,
        gray: np.ndarray,
        mask: np.ndarray,
    ) -> None:
        kps = np.asarray(kps_5, dtype=np.float64).reshape(-1, 2)
        self.frame = frame
        self.center = kps.mean(axis=0)
        self.size = float(np.ptp(kps, axis=0).max())
        self.track_id = int(track_id)
        self.gray = gray
        self.mask = mask
        # Full-size tensor of the face's own worker, dropped once it is used.
        self.protection: Any = None
        self.lock = threading.Lock()
        # Same as ``mask`` when there was no usable history.
        self.smoothed = mask
        self.resolved = False


class HairFrame:
    """One submitted frame, linked to the one submitted before it."""

    def __init__(self, number: int, previous: Optional["HairFrame"]) -> None:
        self.number = number
        self.previous = previous
        self.faces: list[HairFace] = []
        self.finished = False
        self.cancelled = False


class HairMaskSmoother:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._pending: deque[HairFrame] = deque()
        self._last: Optional[HairFrame] = None
        self._live: set[HairFrame] = set()
        self._local = threading.local()
        self.timeouts = 0

    # -- frame bookkeeping -------------------------------------------------
    def submit(self, frame_number: int) -> None:
        """Announce the next frame, in playback order, before queueing it."""
        with self._cond:
            frame = HairFrame(int(frame_number), self._last)
            self._pending.append(frame)
            self._live.add(frame)
            self._last = frame

    def begin(self, frame_number: int) -> Optional[HairFrame]:
        """The announced frame a worker has just taken from the queue."""
        with self._cond:
            for frame in self._pending:
                if frame.number == frame_number:
                    self._pending.remove(frame)
                    return frame
        return None

    def finish(self, frame: Optional[HairFrame]) -> None:
        """The worker is done with ``frame``: nobody has to wait for it."""
        if frame is None:
            return
        with self._cond:
            frame.finished = True
            # Cuts the chain, or every past frame would stay in memory.
            frame.previous = None
            self._live.discard(frame)
            self._cond.notify_all()

    def reset(self) -> None:
        """Seek, stop or restart: later frames do not follow the earlier ones."""
        with self._cond:
            for frame in self._live:
                frame.cancelled = True
                frame.previous = None
            self._live.clear()
            self._pending.clear()
            self._last = None
            self._cond.notify_all()

    # -- masks ---------------------------------------------------------------
    def publish(
        self,
        frame: HairFrame,
        kps_5: np.ndarray,
        track_id: int,
        gray: np.ndarray,
        mask: np.ndarray,
    ) -> HairFace:
        """Store a raw mask (float32, 0-1) and its gray crop (uint8)."""
        face = HairFace(frame, kps_5, track_id, gray, mask)
        with self._cond:
            frame.faces.append(face)
            self._cond.notify_all()
        return face

    def smoothed(
        self, face: HairFace, stopped: Optional[Callable[[], bool]] = None
    ) -> Optional[np.ndarray]:
        """Smoothed mask of ``face``, or None when its raw mask has to be used."""
        out = self._resolve(face, time.monotonic() + WAIT_SECONDS, stopped)
        return None if out is face.mask else out

    def _resolve(
        self,
        face: HairFace,
        deadline: float,
        stopped: Optional[Callable[[], bool]],
    ) -> np.ndarray:
        # Locks are always taken from a frame towards earlier ones.
        with face.lock:
            if not face.resolved:
                previous = self._wait_for_previous(face, deadline, stopped)
                if previous is not None:
                    history = self._resolve(previous, deadline, stopped)
                    face.smoothed = self._blend(face, previous.gray, history)
                face.resolved = True
            return face.smoothed

    def _wait_for_previous(
        self,
        face: HairFace,
        deadline: float,
        stopped: Optional[Callable[[], bool]],
    ) -> Optional[HairFace]:
        """The same face in the previous frame, once its mask is published."""
        with self._cond:
            while True:
                frame = face.frame.previous
                if frame is None or face.frame.cancelled:
                    return None
                match = _same_face(face, frame.faces)
                if match is not None or frame.finished:
                    return match
                if stopped is not None and stopped():
                    return None
                left = deadline - time.monotonic()
                if left <= 0:
                    self.timeouts += 1
                    return None
                self._cond.wait(min(left, 0.05))

    def _flow(self) -> cv2.DISOpticalFlow:
        dis = getattr(self._local, "dis", None)
        if dis is None:
            dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
            self._local.dis = dis
        return dis

    def _blend(
        self, face: HairFace, prev_gray: np.ndarray, history: np.ndarray
    ) -> np.ndarray:
        if prev_gray.shape != face.gray.shape:
            return face.mask
        flow = self._flow().calc(face.gray, prev_gray, None)
        h, w = face.gray.shape
        gx, gy = _grid(w, h)
        map_x, map_y = gx + flow[..., 0], gy + flow[..., 1]
        gray = cv2.remap(
            prev_gray,
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        same = cv2.absdiff(gray, face.gray) < MAX_GRAY_DIFF
        if np.count_nonzero(same) < MIN_MATCHING_SHARE * same.size:
            return face.mask
        warped = cv2.remap(
            history,
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        weight = same.astype(np.float32) * HISTORY_WEIGHT
        return cv2.blendLinear(warped, face.mask, weight, 1.0 - weight)


def _same_face(face: HairFace, candidates: list[HairFace]) -> Optional[HairFace]:
    """Nearest candidate that can be ``face`` one frame earlier."""
    best, best_distance = None, face.size
    for other in candidates:
        if face.track_id >= 0 and other.track_id >= 0:
            if face.track_id != other.track_id:
                continue
        if not 0.6 * face.size <= other.size <= 1.7 * face.size:
            continue
        distance = float(np.hypot(*(face.center - other.center)))
        if distance < best_distance:
            best, best_distance = other, distance
    return best


@lru_cache(maxsize=4)
def _grid(w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return gx, gy
