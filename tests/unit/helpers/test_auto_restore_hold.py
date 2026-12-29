import threading

import pytest

from app.helpers.auto_restore_hold import (
    CALIBRATION_FRAMES,
    MAX_FACES,
    AutoRestoreHold,
)

FACE = ("face", 1)


def measure(hold, values, face=FACE, settings="a", start=0):
    return [hold.add(face, settings, start + i, v) for i, v in enumerate(values)]


def test_keeps_the_median_of_the_first_frames():
    hold = AutoRestoreHold()
    values = [(0.1 * i, 0) for i in range(CALIBRATION_FRAMES)]
    measure(hold, values[:-1])
    assert hold.get(FACE, "a") is None
    measure(hold, values[-1:], start=len(values) - 1)
    assert hold.get(FACE, "a") == values[4]
    assert hold.add(FACE, "a", 500, (1.0, 0)) == values[4]


def test_the_same_frame_counts_once():
    hold = AutoRestoreHold()
    for _ in range(50):
        hold.add(FACE, "a", 7, (0.5, 0))
    assert hold.get(FACE, "a") is None


def test_a_blur_is_kept_whole_and_never_averaged():
    hold = AutoRestoreHold()
    values = [(0.0, 2), (0.6, 0)] * (CALIBRATION_FRAMES // 2)
    assert measure(hold, values)[-1] == (0.0, 2)
    assert hold.get(FACE, "a") == (0.0, 2)


def test_other_settings_measure_again():
    hold = AutoRestoreHold()
    measure(hold, [(0.5, 0)] * CALIBRATION_FRAMES)
    assert hold.get(FACE, "b") is None
    measure(hold, [(0.9, 0)] * CALIBRATION_FRAMES, settings="b")
    assert hold.get(FACE, "b") == (0.9, 0)


def test_faces_and_restorers_are_apart_and_can_be_forgotten():
    hold = AutoRestoreHold()
    measure(hold, [(0.5, 0)] * CALIBRATION_FRAMES)
    measure(hold, [(0.8, 0)] * CALIBRATION_FRAMES, face=("face", 2))
    hold.forget(FACE)
    hold.forget(("other", 1))
    assert hold.get(FACE, "a") is None
    assert hold.get(("face", 2), "a") == (0.8, 0)


def test_does_not_grow_without_end():
    hold = AutoRestoreHold()
    for i in range(MAX_FACES + 5):
        hold.add((i, 1), "a", 0, (0.5, 0))
    assert len(hold._faces) == MAX_FACES


@pytest.mark.parametrize("workers", [4])
def test_workers_out_of_order_agree_on_one_value(workers):
    hold = AutoRestoreHold()
    late = []

    def work(first):
        for n in reversed(range(first, 200, workers)):
            used = hold.add(FACE, "a", n, (n / 200, 0))
            if hold.get(FACE, "a") is not None:
                late.append(hold.get(FACE, "a"))
            assert 0 <= used[0] <= 1

    threads = [threading.Thread(target=work, args=(i,)) for i in range(workers)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(set(late)) == 1
