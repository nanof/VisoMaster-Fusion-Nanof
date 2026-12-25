"""The preview skips source frames instead of playing in slow motion."""

import threading
import time
from types import SimpleNamespace

import pytest

import app.ui.widgets.actions.common_actions  # noqa: F401  (import cycle)
from app.helpers import miscellaneous as misc_helpers
from app.processors.video_processor import VideoProcessor

FPS = 100.0


class _Capture:
    def __init__(self, frames: int = 100_000) -> None:
        self.pos = 0
        self.frames = frames

    def grab(self) -> bool:
        if self.pos >= self.frames:
            return False
        self.pos += 1
        return True


def _processor(*, behind: int = 50, sound: bool = False, markers=()) -> VideoProcessor:
    vp = VideoProcessor.__new__(VideoProcessor)
    vp.main_window = SimpleNamespace(
        control={},
        markers={m: {} for m in markers},
        liveSoundButton=SimpleNamespace(isChecked=lambda: sound),
    )
    vp.state_lock = threading.Lock()
    vp.file_type = "video"
    vp.recording = False
    vp.processing = True
    vp.is_processing_segments = False
    vp.is_playing_segments = False
    vp.playback_started = False
    vp._playback_segment_end = None
    vp._playback_benchmark_same_frame_active = False
    vp._used_ffmpeg_cap = False
    vp.ffmpeg_input_sp = None
    vp.media_capture = _Capture()
    vp.media_capture.pos = 10
    vp.fps = FPS
    vp.max_frame_number = 99_999
    vp.max_display_buffer_size = 80
    vp.num_threads = 4
    vp.worker_threads = []
    vp.current_frame_number = 10
    vp._playback_gap_prev = {}
    vp._playback_gap_next = {}
    vp._playback_feed_times = {}
    vp._reset_playback_catchup()
    vp._playback_use_wall_clock = True
    vp._playback_clock_wait_first_frame = False
    vp._wall_clock_use_audio_file_rate = False
    vp._playback_clock_anchor_frame = 10
    vp._playback_clock_t0 = time.perf_counter() - behind / FPS
    return vp


def test_frames_the_clock_has_passed_are_skipped() -> None:
    vp = _processor(behind=50)
    vp._skip_input_to_playback_clock()
    assert 60 <= vp.current_frame_number <= 65
    assert vp.media_capture.pos == vp.current_frame_number


def test_nothing_is_skipped_while_reading_is_ahead_of_the_clock() -> None:
    vp = _processor(behind=0)
    vp.current_frame_number = 40
    vp._playback_latency_sec = 0.5
    vp._skip_input_to_playback_clock()
    assert vp.current_frame_number == 40


def test_once_behind_the_reader_aims_ahead_of_the_clock() -> None:
    def at(**kw):
        return VideoProcessor.playback_catchup_frame(20, 15, 12, **kw)

    assert at(catching_up=False) == 20
    assert at(catching_up=True) == 27
    assert at(catching_up=True, limits=[22, 90]) == 22
    assert at(catching_up=True, limits=[5]) == 27


def test_a_marker_is_never_jumped_over() -> None:
    vp = _processor(behind=50, markers=(5, 30, 45))
    vp._skip_input_to_playback_clock()
    assert vp.current_frame_number == 30


def test_the_last_frame_and_the_segment_end_are_kept() -> None:
    vp = _processor(behind=50)
    vp.max_frame_number = 33
    vp._skip_input_to_playback_clock()
    assert vp.current_frame_number == 33

    vp = _processor(behind=50)
    vp.is_playing_segments = True
    vp._playback_segment_end = 25
    vp._skip_input_to_playback_clock()
    assert vp.current_frame_number == 25


@pytest.mark.parametrize(
    "attribute, value",
    [
        ("recording", True),
        ("is_processing_segments", True),
        ("_playback_benchmark_same_frame_active", True),
        ("_playback_use_wall_clock", False),
        ("_playback_clock_wait_first_frame", True),
    ],
)
def test_only_a_running_preview_skips(attribute: str, value: bool) -> None:
    vp = _processor(behind=50)
    setattr(vp, attribute, value)
    vp._skip_input_to_playback_clock()
    assert vp.current_frame_number == 10


def test_recordings_keep_the_full_queue() -> None:
    vp = _processor()
    assert vp._preview_queue_limit() == 6
    vp.recording = True
    assert vp._preview_queue_limit() == 80


def test_the_clock_waits_when_not_even_reading_keeps_up() -> None:
    vp = _processor(behind=500)
    vp._skip_input_to_playback_clock()
    assert vp.current_frame_number == 10
    assert vp._expected_frame_from_wall_clock() <= 15


def test_with_live_sound_the_picture_follows_the_sound() -> None:
    vp = _processor(behind=500, sound=True)
    vp._skip_input_to_playback_clock()
    assert vp.current_frame_number == 110  # At most one second at a time.


def test_a_read_failure_while_skipping_stops_there() -> None:
    vp = _processor(behind=50)
    vp.media_capture.frames = 20
    vp._skip_input_to_playback_clock()
    assert vp.current_frame_number == 20


def test_detection_interval_survives_a_regular_stride() -> None:
    vp = _processor()
    detected = []
    for fn in range(1, 42, 2):  # Never a multiple of 4.
        vp._note_preview_frame_fed(fn)
        if vp.frame_reaches_multiple(fn, 4):
            detected.append(fn)
    assert detected == list(range(5, 42, 4))


def test_detection_interval_is_unchanged_without_gaps() -> None:
    vp = _processor()
    for fn in range(1, 30):
        assert vp.frame_reaches_multiple(fn, 5) == (fn % 5 == 0)


def test_gaps_are_forgotten_when_a_frame_is_fed_again_in_sequence() -> None:
    vp = _processor()
    vp._note_preview_frame_fed(4)
    vp._note_preview_frame_fed(9)
    assert vp._frame_fed_before(9) == 4
    vp._playback_last_fed = 8
    vp._note_preview_frame_fed(9)
    assert vp._frame_fed_before(9) == 8


def test_skip_frames_reports_how_many_it_passed() -> None:
    capture = _Capture(frames=5)
    assert misc_helpers.skip_frames(capture, 3) == 3
    assert misc_helpers.skip_frames(capture, 3) == 2
