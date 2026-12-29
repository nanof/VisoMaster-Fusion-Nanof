"""Seeking with the mouse keeps the video playing, and loops restart at frame 0."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PySide6 import QtCore

from app.processors.video_processor import VideoProcessor
from app.ui.widgets.actions import video_control_actions as vca
from app.ui.widgets.actions.video_seek_actions import ThumbnailTrackWidget
from app.ui.widgets.event_filters import VideoSeekSliderEventFilter


class _Slider:
    def __init__(self, value=0):
        self._value = value
        self.blockSignals = MagicMock()

    def value(self):
        return self._value

    def setValue(self, value):
        self._value = value


@pytest.fixture
def window(monkeypatch):
    vp = SimpleNamespace(
        file_type="video",
        processing=False,
        recording=False,
        is_processing_segments=False,
        media_capture=SimpleNamespace(isOpened=lambda: True),
        current_frame_number=40,
        next_frame_to_display=40,
        max_frame_number=100,
        process_current_frame=MagicMock(),
    )
    mw = SimpleNamespace(
        video_processor=vp,
        control={"VideoPlaybackLoopToggle": False},
        videoSeekSlider=_Slider(40),
        buttonMediaPlay=MagicMock(),
        _seek_gesture_had_playback=False,
    )
    played = []

    def fake_play(main_window, checked, resumed):
        assert resumed  # Not a press of Play: a cancelled build must not start again
        played.append(main_window.videoSeekSlider.value())
        vp.processing = True

    monkeypatch.setattr(vca, "play_video", fake_play)
    monkeypatch.setattr(vca, "run_post_seek_actions", lambda *a: None)
    mw.played = played
    return mw


def test_release_resumes_when_the_video_was_playing(window):
    window._seek_gesture_had_playback = True
    vca.on_slider_released(window)
    assert window.played == [40]
    window.video_processor.process_current_frame.assert_not_called()


def test_release_processes_one_frame_when_paused(window):
    vca.on_slider_released(window)
    assert window.played == []
    window.video_processor.process_current_frame.assert_called_once_with()


@pytest.mark.parametrize("loop, expected", [(False, []), (True, [0])])
def test_seek_to_the_end_only_continues_when_looping(window, loop, expected):
    window.control["VideoPlaybackLoopToggle"] = loop
    window.video_processor.current_frame_number = 100
    window.videoSeekSlider.setValue(100)
    window._seek_gesture_had_playback = True
    vca.on_slider_released(window)
    assert window.played == expected
    assert window.video_processor.process_current_frame.called is not loop


def test_thumbnail_release_notifies_the_seek_only_once():
    slider = MagicMock()
    event = SimpleNamespace(button=lambda: QtCore.Qt.MouseButton.LeftButton)
    ThumbnailTrackWidget.mouseReleaseEvent(
        SimpleNamespace(main_window=SimpleNamespace(videoSeekSlider=slider)), event
    )
    slider.setSliderDown.assert_called_once_with(False)
    slider.sliderReleased.emit.assert_not_called()


def test_loop_restarts_at_the_beginning_when_play_started_midway():
    slider = _Slider(70)
    starts = []
    vp = SimpleNamespace(
        main_window=SimpleNamespace(
            control={"VideoPlaybackLoopToggle": True}, videoSeekSlider=slider
        ),
        file_type="video",
        is_processing_segments=False,
        recording=False,
        next_frame_to_display=101,
        max_frame_number=100,
        _playback_input_end=None,
        _playback_benchmark_same_frame_active=False,
        # The real stop puts the slider back where playback started.
        stop_processing=lambda block: slider.setValue(70),
        process_video=lambda: starts.append(slider.value()),
    )
    VideoProcessor.display_next_frame(vp)
    assert starts == [0]


def test_seek_keeps_the_clicked_frame_after_stopping_playback(window, monkeypatch):
    """The stop puts the slider back on the last played frame."""
    vp, slider = window.video_processor, window.videoSeekSlider
    slider.isSliderDown = lambda: False
    slider._vm_seek_mouse_down = True
    slider.setValue(80)
    window._seek_slider_preview_scheduled = True
    vp.stop_processing = lambda **k: slider.setValue(40) or True
    for name in ("update_video_time_line_edit", "update_drop_frame_button_label"):
        monkeypatch.setattr(vca, name, lambda *a: None)

    vca.on_change_video_seek_slider(window, 80)

    assert slider.value() == 80
    assert vp.next_frame_to_display == 80


@pytest.mark.parametrize("capped, expected", [(True, 719), (False, 359)])
def test_timeline_uses_source_frames_while_the_fps_cap_is_active(capped, expected):
    mw = SimpleNamespace(
        video_processor=SimpleNamespace(_used_ffmpeg_cap=capped, max_frame_number=359),
        videoSeekSlider=SimpleNamespace(maximum=lambda: 719),
    )
    assert vca.timeline_last_frame(mw) == expected


@pytest.mark.parametrize("capped, expected", [(True, 600), (False, 359)])
def test_playback_clock_starts_at_the_seek_position_with_the_fps_cap(capped, expected):
    """Clamping to the capped length froze the preview after seeking past it."""
    vp = SimpleNamespace(
        file_type="video",
        next_frame_to_display=0,
        max_frame_number=359,
        _used_ffmpeg_cap=capped,
        main_window=SimpleNamespace(
            videoSeekSlider=SimpleNamespace(value=lambda: 600, maximum=lambda: 719)
        ),
    )
    assert VideoProcessor._timeline_frame_from_ui(vp) == expected


@pytest.mark.parametrize("playing", [True, False])
def test_wheel_resumes_only_when_the_video_was_playing(window, monkeypatch, playing):
    vp = window.video_processor
    vp.processing = playing

    def seek(main_window):
        vp.processing = False

    monkeypatch.setattr(vca, "advance_video_slider_by_n_frames", seek)
    active = []
    timer = SimpleNamespace(
        isActive=lambda: bool(active), start=lambda: active.append(True)
    )
    wheel_filter = SimpleNamespace(main_window=window, _wheel_resume_timer=timer)
    event = SimpleNamespace(
        type=lambda: QtCore.QEvent.Type.Wheel,
        angleDelta=lambda: QtCore.QPoint(0, 120),
    )

    for _ in range(3):
        assert VideoSeekSliderEventFilter.eventFilter(wheel_filter, None, event)
    assert len(active) == (3 if playing else 0)
    assert window.played == []

    VideoSeekSliderEventFilter._resume_after_wheel(wheel_filter)
    assert window.played == ([40] if playing else [])
