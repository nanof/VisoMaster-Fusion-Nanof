import threading
import time

import numpy as np
import pytest

from app.helpers import hair_mask_smoother
from app.helpers.hair_mask_smoother import SMOOTH_SIZE, HairMaskSmoother

KPS = np.array([[40, 40], [80, 40], [60, 60], [45, 80], [75, 80]], dtype=np.float32)


def gray(seed=0):
    noise = np.random.default_rng(seed).integers(0, 255, (16, 16), dtype=np.uint8)
    return np.kron(noise, np.ones((16, 16), dtype=np.uint8))


def mask(value):
    return np.full((SMOOTH_SIZE, SMOOTH_SIZE), value, dtype=np.float32)


def run_in_order(values, picture):
    smoother = HairMaskSmoother()
    out = []
    for i, value in enumerate(values):
        smoother.submit(i)
        frame = smoother.begin(i)
        face = smoother.publish(frame, KPS, 1, picture, mask(value))
        smoother.smoothed(face)
        out.append(face.smoothed)
        smoother.finish(frame)
    return out


def test_first_frame_keeps_its_mask_and_later_ones_are_smoothed():
    smoother = HairMaskSmoother()
    picture = gray()
    results = []
    for i, value in enumerate((1.0, 0.0)):
        smoother.submit(i)
        frame = smoother.begin(i)
        results.append(
            smoother.smoothed(smoother.publish(frame, KPS, 1, picture, mask(value)))
        )
        smoother.finish(frame)
    assert results[0] is None
    assert results[1].mean() == pytest.approx(
        hair_mask_smoother.HISTORY_WEIGHT, abs=1e-3
    )


def test_workers_in_any_order_give_the_sequential_result():
    values = list(np.random.default_rng(1).random(24))
    picture = gray()
    expected = run_in_order(values, picture)
    smoother = HairMaskSmoother()
    for i in range(len(values)):
        smoother.submit(i)
    results = {}
    tasks = iter(range(len(values)))
    lock = threading.Lock()
    delays = np.random.default_rng(2).random((len(values), 2)) * 0.02

    def work():
        while True:
            with lock:
                i = next(tasks, None)
                if i is None:
                    return
                frame = smoother.begin(i)
            time.sleep(delays[i][0])
            face = smoother.publish(frame, KPS, 1, picture, mask(values[i]))
            time.sleep(delays[i][1])
            smoother.smoothed(face)
            results[i] = face.smoothed
            smoother.finish(frame)

    threads = [threading.Thread(target=work) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert smoother.timeouts == 0
    for i, want in enumerate(expected):
        np.testing.assert_array_equal(results[i], want)


def test_does_not_wait_for_a_frame_that_ended_without_the_face():
    smoother = HairMaskSmoother()
    smoother.submit(0)
    smoother.submit(1)
    smoother.finish(smoother.begin(0))
    face = smoother.publish(smoother.begin(1), KPS, 1, gray(), mask(1))
    start = time.monotonic()
    assert smoother.smoothed(face) is None
    assert time.monotonic() - start < 0.5
    assert smoother.timeouts == 0


@pytest.mark.parametrize("how", ["timeout", "stop", "reset"])
def test_waiting_for_a_stuck_frame_ends(monkeypatch, how):
    monkeypatch.setattr(
        hair_mask_smoother, "WAIT_SECONDS", 0.1 if how == "timeout" else 30
    )
    smoother = HairMaskSmoother()
    smoother.submit(0)
    smoother.submit(1)
    smoother.begin(0)
    face = smoother.publish(smoother.begin(1), KPS, 1, gray(), mask(1))
    if how == "reset":
        threading.Timer(0.1, smoother.reset).start()
    start = time.monotonic()
    assert smoother.smoothed(face, lambda: how == "stop") is None
    assert time.monotonic() - start < 5
    assert smoother.timeouts == (1 if how == "timeout" else 0)


def second_frame(kps, track_id, picture, reset=False):
    """Smoothed mask of a face after a frame with KPS, track 1 and gray(0)."""
    smoother = HairMaskSmoother()
    smoother.submit(0)
    frame = smoother.begin(0)
    smoother.publish(frame, KPS, 1, gray(), mask(1))
    if reset:
        smoother.reset()
    smoother.submit(7)  # the preview may skip frames
    smoother.finish(frame)
    face = smoother.publish(smoother.begin(7), kps, track_id, picture, mask(0))
    return smoother.smoothed(face)


@pytest.mark.parametrize(
    "kps,track_id,seed,reset,smoothed",
    [
        (KPS + 5, 1, 0, False, True),
        (KPS + 5, -1, 0, False, True),  # no tracker
        (KPS + 5, 2, 0, False, False),  # another tracked face
        (KPS + 90, -1, 0, False, False),  # another place
        (KPS, 1, 5, False, False),  # a cut
        (KPS, 1, 0, True, False),  # a seek
    ],
)
def test_history_is_only_used_for_the_same_face(kps, track_id, seed, reset, smoothed):
    assert (second_frame(kps, track_id, gray(seed), reset) is not None) == smoothed


def test_two_faces_keep_their_own_history():
    smoother = HairMaskSmoother()
    picture = gray()
    for i in range(2):
        smoother.submit(i)
    first = smoother.begin(0)
    smoother.publish(first, KPS, -1, picture, mask(1))
    smoother.publish(first, KPS + 90, -1, picture, mask(0))
    second = smoother.begin(1)
    right = smoother.publish(second, KPS + 92, -1, picture, mask(0))
    left = smoother.publish(second, KPS + 2, -1, picture, mask(1))
    assert smoother.smoothed(right).max() == 0
    assert smoother.smoothed(left).min() == pytest.approx(1, abs=1e-3)


def test_finished_frames_are_released():
    smoother = HairMaskSmoother()
    for i in range(5):
        smoother.submit(i)
        frame = smoother.begin(i)
        smoother.publish(frame, KPS, 1, gray(), mask(1))
        smoother.finish(frame)
        assert frame.previous is None
    assert not smoother._live and not smoother._pending
