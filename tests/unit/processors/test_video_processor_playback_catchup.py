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


def _file_that_ends_early(**changes: object) -> tuple[VideoProcessor, list[str]]:
    vp = _processor()
    vp.main_window.control["VideoPlaybackLoopToggle"] = False
    vp.max_frame_number = 100
    vp.next_frame_to_display = 80
    vp._playback_last_fed = 97
    for name, value in changes.items():
        setattr(vp, name, value)
    events: list[str] = []
    vp.stop_processing = lambda block=False: events.append("stop")
    vp._end_unreadable_input()
    return vp, events


def test_playback_shows_what_was_read_before_an_unreadable_end() -> None:
    vp, events = _file_that_ends_early()
    assert vp.next_frame_to_display == 80

    vp.processing = False  # Only the end-of-media check runs.
    vp.next_frame_to_display = 97
    vp.display_next_frame()
    assert events == []

    vp.next_frame_to_display = 98
    vp.display_next_frame()
    assert events == ["stop"]


@pytest.mark.parametrize(
    "changes",
    [
        {"recording": True},  # The recording drains its own tail.
        {"_playback_last_fed": None},  # Nothing was read, nothing to wait for.
    ],
)
def test_an_unreadable_end_otherwise_goes_past_the_last_frame(changes) -> None:
    vp, _ = _file_that_ends_early(**changes)
    assert vp.next_frame_to_display == 101
    assert vp._playback_input_end is None


def test_a_jump_forgets_the_unreadable_end() -> None:
    vp, _ = _file_that_ends_early()
    vp._reset_playback_catchup()
    assert vp._playback_input_end is None


def test_an_unreadable_frame_after_a_jump_falls_back_to_the_ones_before() -> None:
    vp, _ = _file_that_ends_early(current_frame_number=100)
    assert vp._step_back_from_unreadable_frame()
    assert (vp.current_frame_number, vp._feeder_deferred_seek_read) == (99, 99)
    assert vp._playback_unreadable_from == 100
    assert vp._step_back_from_unreadable_frame()
    assert vp.current_frame_number == 98
    assert not vp._step_back_from_unreadable_frame()  # 97 was already read.


def test_recordings_do_not_step_back() -> None:
    vp, _ = _file_that_ends_early(current_frame_number=100, recording=True)
    assert not vp._step_back_from_unreadable_frame()


def _segment_jump(monkeypatch, *, audio_master: bool = False):
    """A preview whose reader has just jumped to the segment that starts at 300."""
    vp = _processor(sound=True)
    vp.main_window.control["LiveSoundDelayDecimalSlider"] = 0.3
    vp._segment_sound_frame = 300
    vp._segment_sound_show_at = 0.0
    vp._wall_clock_use_audio_file_rate = audio_master
    vp._audio_sync_wall_t0 = 0.0
    vp.frames_to_display = {}
    vp.ffplay_sound_sp = object()
    now = [1000.0]
    calls = []
    monkeypatch.setattr(time, "perf_counter", lambda: now[0])
    vp._preview_neural_decouple_display_active = lambda: False

    def stop():
        calls.append("stop")
        vp.ffplay_sound_sp = None

    def start(at_frame=None):
        calls.append(at_frame)
        vp.ffplay_sound_sp = object()
        vp._audio_sync_wall_t0 = now[0]

    vp.stop_live_sound = stop
    vp.start_live_sound = start
    return vp, now, calls


@pytest.mark.parametrize("audio_master", [False, True])
def test_the_sound_restarts_with_each_segment(monkeypatch, audio_master) -> None:
    vp, now, calls = _segment_jump(monkeypatch, audio_master=audio_master)

    assert vp._hold_picture_for_segment_sound()
    assert vp._hold_picture_for_segment_sound()
    assert calls == ["stop"]  # Silent until the first frame is ready.

    vp.frames_to_display[300] = object()
    assert vp._hold_picture_for_segment_sound()
    now[0] += 0.29
    assert vp._hold_picture_for_segment_sound()
    now[0] += 0.02
    assert not vp._hold_picture_for_segment_sound()
    assert not vp._hold_picture_for_segment_sound()
    assert calls == ["stop", 300]
    if audio_master:
        assert vp._playback_clock_anchor_frame == 300
        assert vp._playback_clock_t0 == 1000.0


def test_the_picture_does_not_wait_without_a_segment_jump(monkeypatch) -> None:
    vp, _, calls = _segment_jump(monkeypatch)
    vp._segment_sound_frame = None
    assert not vp._hold_picture_for_segment_sound()
    assert calls == []


def test_a_segment_ends_when_its_last_frame_was_displayed(monkeypatch) -> None:
    vp = _processor()
    now = [1000.0]
    monkeypatch.setattr(time, "perf_counter", lambda: now[0])
    vp._playback_segment_idle_since = 0.0
    vp._raw_frame_queue = None
    vp.frame_queue = SimpleNamespace(unfinished_tasks=1)
    vp.frames_to_display = {144: object()}
    vp._playback_last_fed = 144
    vp.next_frame_to_display = 140
    assert not vp._playback_segment_shown()
    vp.next_frame_to_display = 145
    assert vp._playback_segment_shown()

    # The last frame was lost: nothing is on its way any more.
    vp.next_frame_to_display = 144
    vp.frames_to_display = {}
    now[0] += 10
    assert not vp._playback_segment_shown()
    vp.frame_queue.unfinished_tasks = 0
    assert not vp._playback_segment_shown()
    now[0] += 0.6
    assert vp._playback_segment_shown()
