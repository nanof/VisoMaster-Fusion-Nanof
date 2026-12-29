"""Strength of Auto Restore, measured on the first frames and then kept.

Auto Restore searches, frame by frame, how much of the restored face makes the
swap as sharp as the original face. Pool workers handle frames in parallel, so
the values found cannot live in a worker: this object is shared by all of them.

A strength is the pair the search returns: the share of the restored face (0-1)
and, when even the face without restoring is too sharp, a blur step instead.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Hashable

# Frames measured before the value is kept.
CALIBRATION_FRAMES = 10
MAX_FACES = 64

Strength = tuple[float, int]


def _order(strength: Strength) -> float:
    """More blur, then less restoring, then more restoring."""
    alpha, blur = strength
    return -float(blur) if blur > 0 else float(alpha)


class AutoRestoreHold:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        # (face, slot) -> (settings, {frame number: strength}, kept strength)
        self._faces: OrderedDict[
            Hashable, tuple[Hashable, dict[int, Strength], list[Strength]]
        ] = OrderedDict()

    def get(self, face: Hashable, settings: Hashable) -> Strength | None:
        """The kept strength, or None while the face still has to be measured."""
        with self._lock:
            entry = self._faces.get(face)
            if entry is None or entry[0] != settings or not entry[2]:
                return None
            return entry[2][0]

    def add(
        self, face: Hashable, settings: Hashable, frame_number: int, strength: Strength
    ) -> Strength:
        """Store what ``frame_number`` measured; returns the strength to use in it.

        That is the median so far, so nothing jumps when the value gets kept.
        """
        with self._lock:
            entry = self._faces.get(face)
            if entry is None or entry[0] != settings:
                entry = (settings, {}, [])
                self._faces[face] = entry
            self._faces.move_to_end(face)
            while len(self._faces) > MAX_FACES:
                self._faces.popitem(last=False)
            _, measured, kept = entry
            if kept:
                return kept[0]
            measured[int(frame_number)] = strength
            ranked = sorted(measured.values(), key=_order)
            # Always a measured pair: a blur and a share cannot be averaged.
            median = ranked[(len(ranked) - 1) // 2]
            if len(measured) >= CALIBRATION_FRAMES:
                kept.append(median)
            return median

    def forget(self, face: Hashable) -> None:
        """Auto Restore is off for this face: measure again when it is back."""
        if face in self._faces:
            with self._lock:
                self._faces.pop(face, None)
