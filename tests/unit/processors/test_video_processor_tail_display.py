"""Recording tail drain writes the expected frame before any later ready frame."""

import time
from types import SimpleNamespace

import pytest

from app.processors.video_processor import VideoProcessor


def _choose(**overrides: object) -> int:
    kwargs = {
        "next_frame": 10,
        "ready_frames": {10: "a", 11: "b"},
        "draining_tail": False,
        "unfinished_tasks": 1,
        "force_finalize": False,
    }
    kwargs.update(overrides)
    return VideoProcessor.choose_display_frame(**kwargs)  # type: ignore[arg-type]


def test_playback_keeps_the_expected_frame_even_if_a_later_one_is_ready():
    assert _choose() == 10


def test_tail_waits_for_the_expected_frame_while_a_worker_may_still_deliver_it():
    assert (
        _choose(
            draining_tail=True,
            ready_frames={11: "later"},
            unfinished_tasks=1,
        )
        == 10
    )


def test_tail_writes_the_expected_frame_when_it_is_already_ready():
    assert (
        _choose(
            draining_tail=True,
            ready_frames={10: "now", 11: "later"},
            unfinished_tasks=0,
        )
        == 10
    )


def test_tail_flushes_the_smallest_ready_frame_when_the_queue_is_empty():
    assert (
        _choose(
            draining_tail=True,
            ready_frames={12: "a", 11: "b"},
            unfinished_tasks=0,
        )
        == 11
    )


def test_tail_flushes_when_the_stall_watchdog_fires():
    assert (
        _choose(
            draining_tail=True,
            ready_frames={11: "later"},
            unfinished_tasks=2,
            force_finalize=True,
        )
        == 11
    )


def test_tail_with_nothing_ready_stays_on_the_expected_frame():
    assert _choose(draining_tail=True, ready_frames={}, unfinished_tasks=0) == 10


def test_a_frame_stays_in_the_buffer_while_the_encoder_is_behind():
    frames = {10: "frame"}
    retries: list[int] = []
    vp = SimpleNamespace(
        main_window=SimpleNamespace(control={"VideoPlaybackLoopToggle": False}),
        file_type="video",
        is_processing_segments=False,
        recording=True,
        processing=True,
        next_frame_to_display=10,
        max_frame_number=100,
        _playback_input_end=None,
        _playback_benchmark_same_frame_active=False,
        target_delay_sec=0.005,
        frames_to_display=frames,
        _recording_writer=SimpleNamespace(full=True),
        _arm_display_metronome_retry_ms=retries.append,
    )
    VideoProcessor.display_next_frame(vp)
    assert (frames, vp.next_frame_to_display, len(retries)) == ({10: "frame"}, 10, 1)


@pytest.mark.parametrize(
    ("busy", "alive", "waited_sec", "gives_up"),
    [
        (True, True, 60, False),  # Loading a model: the frames left still count.
        (True, True, 700, True),
        (False, True, 5, False),
        (False, True, 9, True),  # Nobody working: the pending count is stuck.
        (True, False, 9, True),
    ],
)
def test_the_tail_waits_for_a_worker_that_is_still_on_a_frame(
    busy, alive, waited_sec, gives_up
):
    vp = SimpleNamespace(
        frames_to_display={},
        worker_threads=[SimpleNamespace(is_alive=lambda: alive, busy=busy)],
        tail_pending_stall_start_sec=time.perf_counter() - waited_sec,
        tail_force_finalize_due_to_stall=False,
        _safe_unfinished_tasks=lambda: 4,
    )
    assert VideoProcessor._handle_tail_drain_wait(vp, 0)
    assert vp.tail_force_finalize_due_to_stall is gives_up
