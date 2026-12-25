"""Motion-compensated temporal smoothing of swapped faces (anti-flicker).

Runs at the ordered display/record point: workers finish frames out of order,
so per-frame state cannot live in them. For every swapped face, the previous
output is aligned to the current frame with DIS optical flow (CPU) and blended
in where the two agree. Pixels that really changed (mouth, eyes, occlusions)
disagree with the warped previous frame and keep the current value, which
avoids ghosting while removing texture shimmer and edge flicker.
"""

from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Optional, Sequence

import cv2
import numpy as np

SCENE_CUT_MAD = 42.0
# Context around each face box for the flow: faces move between frames.
BOX_MARGIN = 0.25
FLOW_MAX_SIDE = 160
# Blend weight at strength 100 for pixels that match the warped previous frame.
MAX_WEIGHT = 0.7
# Photometric gate: weight falls by e for each SIGMA levels (0-255) of difference.
SIGMA = 8.0
# Largest uniform brightness change (0-255) still treated as flicker. A bigger
# offset over the whole region is a real change (a face appearing, a cut).
MAX_BRIGHTNESS_OFFSET = 8.0

NormBox = Sequence[float]  # (x1, y1, x2, y2) as fractions of the frame size


class FaceAntiFlicker:
    """Not thread-safe: call it from one thread at a time (one ordered executor)."""

    def __init__(self) -> None:
        self._local = threading.local()
        self._pool: Optional[ThreadPoolExecutor] = None
        self.reset()

    def reset(self) -> None:
        self._prev: Optional[np.ndarray] = None
        self._prev_fn: Optional[int] = None

    def _remember(self, frame: np.ndarray, fn: int) -> None:
        # Always a private copy: callers may draw on the frame they get back.
        self._prev = frame.copy()
        self._prev_fn = fn

    def _flow(self) -> cv2.DISOpticalFlow:
        # One DIS instance per thread: faces are processed in parallel.
        dis = getattr(self._local, "dis", None)
        if dis is None:
            dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
            self._local.dis = dis
        return dis

    def _map(self, fn, items: list) -> list:
        if len(items) <= 1:
            return [fn(i) for i in items]
        if self._pool is None:
            self._pool = ThreadPoolExecutor(
                max_workers=4, thread_name_prefix="AntiFlicker"
            )
        return list(self._pool.map(fn, items))

    def apply(
        self,
        frame: np.ndarray,
        frame_number: int,
        boxes: Optional[Sequence[NormBox]],
        strength: float,
        previous: Optional[int] = None,
    ) -> np.ndarray:
        """Smooth the face regions of ``frame`` against the previous output.

        Writes into ``frame`` and returns it: the caller must own the array.

        ``strength`` is 0-100. Without boxes, on non-consecutive frames or at a scene
        cut the state restarts from this frame. A face that appears or is missed is
        not a restart: the previous frame is whole, and the photometric gate shuts
        wherever the previous content does not match.

        ``previous`` is the frame that comes before this one when the source skips
        some (default: ``frame_number - 1``).
        """
        if previous is None:
            previous = frame_number - 1
        if strength <= 0 or boxes is None or frame.ndim != 3:
            self.reset()
            return frame
        w_max = MAX_WEIGHT * min(float(strength), 100.0) / 100.0
        prev = self._prev
        if (
            prev is None
            or prev.shape != frame.shape
            or self._prev_fn is None
            or previous != self._prev_fn
            or not boxes
            or _mad(prev, frame) > SCENE_CUT_MAD
        ):
            self._remember(frame, frame_number)
            return frame

        h, w = frame.shape[:2]
        regions = [r for r in (_expanded_region(b, w, h) for b in boxes) if r]

        def _one(region) -> np.ndarray:
            x1, y1, x2, y2, inner = region
            return self._smooth_region(
                frame[y1:y2, x1:x2], prev[y1:y2, x1:x2], inner, w_max
            )

        # OpenCV releases the GIL, so faces run in parallel. All regions are read
        # before any is written, so overlapping faces see the unsmoothed frame.
        results = self._map(_one, regions)
        # In place: saves a full-frame copy (25 MB at 4K) per displayed frame.
        for (x1, y1, x2, y2, _inner), res in zip(regions, results):
            frame[y1:y2, x1:x2] = res

        # Recursive: the next frame is compared with this smoothed output.
        self._remember(frame, frame_number)
        return frame

    def _flow_and_weight(
        self,
        g_cur: np.ndarray,
        g_prev: np.ndarray,
        inner: tuple[float, float, float, float],
        scale: float,
        w_max: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Flow (current -> previous) and blend weight, both at flow resolution."""
        sh, sw = g_cur.shape[:2]
        # flow(x): where pixel x of the current crop was in the previous crop.
        flow = self._flow().calc(g_cur, g_prev, None)

        # The gate is computed at flow resolution: downsampling averages out the
        # per-pixel shimmer, so it only reacts to real changes. A uniform
        # brightness offset is flicker too and is not allowed to close it.
        gx, gy = _grid(sw, sh)
        g_warp = cv2.remap(
            g_prev,
            gx + flow[..., 0],
            gy + flow[..., 1],
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        delta = g_cur.astype(np.float32) - g_warp.astype(np.float32)
        offset = float(
            np.clip(np.median(delta), -MAX_BRIGHTNESS_OFFSET, MAX_BRIGHTNESS_OFFSET)
        )
        delta = np.abs(cv2.GaussianBlur(delta - offset, (3, 3), 0))
        weight = (w_max * np.exp(-delta / SIGMA)) * _feather(
            (sh, sw), tuple(v * scale for v in inner)
        )
        return flow, weight.astype(np.float32)

    def _smooth_region(
        self,
        cur: np.ndarray,
        prev: np.ndarray,
        inner: tuple[float, float, float, float],
        w_max: float,
    ) -> np.ndarray:
        ch, cw = cur.shape[:2]
        scale, sw, sh = _flow_size(cw, ch)
        g_cur = cv2.resize(
            cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY),
            (sw, sh),
            interpolation=cv2.INTER_AREA,
        )
        g_prev = cv2.resize(
            cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY),
            (sw, sh),
            interpolation=cv2.INTER_AREA,
        )
        flow, weight = self._flow_and_weight(g_cur, g_prev, inner, scale, w_max)
        weight = cv2.resize(weight, (cw, ch), interpolation=cv2.INTER_LINEAR)
        flow = cv2.resize(flow, (cw, ch), interpolation=cv2.INTER_LINEAR)
        gx, gy = _grid(cw, ch)
        warped = cv2.remap(
            prev,
            cv2.scaleAdd(flow[..., 0], cw / float(sw), gx),
            cv2.scaleAdd(flow[..., 1], ch / float(sh), gy),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return cv2.blendLinear(warped, cur, weight, 1.0 - weight)


class OrderedAntiFlicker:
    """Runs a FaceAntiFlicker on one background thread, in frame order, ahead of
    display, so its cost leaves the display thread.

    Frame n can only be smoothed once n-1 is, so work goes through a single
    worker thread. The display thread calls :meth:`result` for the frame it is
    about to show; :meth:`prefetch` starts the next frames as soon as they are
    buffered. :meth:`invalidate` (seek, flush, settings off) drops queued work:
    stale jobs see an old generation and do nothing.
    """

    MAX_AHEAD = 3

    def __init__(self, antiflicker: Optional[FaceAntiFlicker] = None) -> None:
        self.antiflicker = antiflicker or FaceAntiFlicker()
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="AntiFlickerOrdered"
        )
        self._generation = 0
        self._futures: dict[int, Future] = {}
        self._next: Optional[int] = None

    @property
    def running(self) -> bool:
        """True while a sequence of frames is being smoothed."""
        return self._next is not None

    @property
    def next_frame(self) -> Optional[int]:
        """Frame that may be prefetched next, or None outside a running sequence."""
        if self._next is None or len(self._futures) >= self.MAX_AHEAD:
            return None
        return self._next

    def invalidate(self) -> None:
        self._generation += 1
        self._futures.clear()
        self._next = None
        self._executor.submit(self.antiflicker.reset)

    def _job(self, generation: int, frame, fn, boxes, strength, previous):
        if generation != self._generation:
            return None
        if previous is None:
            return self.antiflicker.apply(frame, fn, boxes, strength)
        return self.antiflicker.apply(frame, fn, boxes, strength, previous)

    def submit(
        self,
        fn: int,
        frame: np.ndarray,
        boxes,
        strength,
        previous: Optional[int] = None,
    ) -> Future:
        """Queue frame ``fn``; ``frame`` is written in place by the worker."""
        fut = self._executor.submit(
            self._job, self._generation, frame, fn, boxes, strength, previous
        )
        self._futures[fn] = fut
        self._next = fn + 1
        return fut

    def result(
        self,
        fn: int,
        frame: np.ndarray,
        boxes,
        strength,
        previous: Optional[int] = None,
    ) -> np.ndarray:
        """Smoothed frame ``fn``, from the prefetched job or computed now.

        Blocks until the job is done: the worker writes into the frame, which is
        about to be shown and recorded, so it must never be returned half-written.
        """
        for k in [k for k in self._futures if k < fn]:
            # Skipped by the display; their jobs still run and keep the state
            # consecutive, or the gap resets it.
            self._futures.pop(k)
        fut = self._futures.pop(fn, None)
        if fut is None:
            follows = fn if previous is None else previous + 1
            if self._futures or (self._next is not None and follows != self._next):
                # A jump (e.g. back to an earlier frame): queued work is stale.
                self.invalidate()
            fut = self.submit(fn, frame, boxes, strength, previous)
            self._futures.pop(fn, None)
        out = fut.result()
        return frame if out is None else out


def _flow_size(cw: int, ch: int) -> tuple[float, int, int]:
    scale = min(1.0, FLOW_MAX_SIDE / float(max(ch, cw)))
    return scale, max(8, int(round(cw * scale))), max(8, int(round(ch * scale)))


_GRID_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def _grid(w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    g = _GRID_CACHE.get((w, h))
    if g is None:
        if len(_GRID_CACHE) > 32:
            _GRID_CACHE.clear()
        g = tuple(
            np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        )
        _GRID_CACHE[(w, h)] = g  # type: ignore[assignment]
    return g  # type: ignore[return-value]


def _mad(a: np.ndarray, b: np.ndarray) -> float:
    sa = a[::8, ::8].astype(np.int16)
    sb = b[::8, ::8].astype(np.int16)
    return float(np.mean(np.abs(sa - sb)))


def _expanded_region(box: NormBox, w: int, h: int):
    bx1, by1, bx2, by2 = (float(v) for v in box)
    bx1, bx2 = bx1 * w, bx2 * w
    by1, by2 = by1 * h, by2 * h
    if bx2 - bx1 < 8 or by2 - by1 < 8:
        return None
    mx, my = (bx2 - bx1) * BOX_MARGIN, (by2 - by1) * BOX_MARGIN
    x1, y1 = max(0, int(bx1 - mx)), max(0, int(by1 - my))
    x2, y2 = min(w, int(bx2 + mx + 1)), min(h, int(by2 + my + 1))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    inner = (bx1 - x1, by1 - y1, bx2 - x1, by2 - y1)
    return x1, y1, x2, y2, inner


def _feather(shape: tuple[int, int], inner: tuple[float, float, float, float]):
    """1 inside the face box, falling smoothly to 0 at the edge of the region."""
    ch, cw = shape
    ix1, iy1, ix2, iy2 = inner
    xs = np.arange(cw, dtype=np.float32)
    ys = np.arange(ch, dtype=np.float32)
    rx = np.minimum(
        np.clip(xs / max(ix1, 1.0), 0, 1),
        np.clip((cw - 1 - xs) / max(cw - ix2, 1.0), 0, 1),
    )
    ry = np.minimum(
        np.clip(ys / max(iy1, 1.0), 0, 1),
        np.clip((ch - 1 - ys) / max(ch - iy2, 1.0), 0, 1),
    )
    m = np.minimum(ry[:, None], rx[None, :])
    return m * m * (3.0 - 2.0 * m)
