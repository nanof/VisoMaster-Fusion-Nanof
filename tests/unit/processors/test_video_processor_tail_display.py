"""Recording tail drain writes the expected frame before any later ready frame."""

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
