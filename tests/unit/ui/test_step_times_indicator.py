"""The time per step over the picture, and its Bench button."""

from types import SimpleNamespace

import pytest
from PySide6 import QtWidgets

from app.ui.widgets import step_times_indicator as module
from app.ui.widgets.actions import video_control_actions as actions


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def shown(qapp):
    parent = QtWidgets.QWidget()
    parent.resize(800, 600)
    below = QtWidgets.QLabel("profile", parent)
    below.setGeometry(600, 8, 190, 40)
    below.hide()
    indicator = module.StepTimesIndicator(parent, below=below)
    yield SimpleNamespace(parent=parent, below=below, indicator=indicator)
    indicator.set_shown(False)
    parent.close()


def test_it_shows_the_slowest_step_first(shown, monkeypatch):
    times = {"Swap (Inswapper128)": 10.0, "GPEN-1024": 39.96, "Tiny": 0.04}
    monkeypatch.setattr(module.step_times, "read", lambda: (20.0, times))
    indicator = shown.indicator
    assert indicator.isHidden() and not indicator._timer.isActive()

    indicator.set_shown(True)
    assert not indicator.isHidden() and indicator._timer.isActive()
    text = indicator.text()
    assert "50 ms per frame (20.0 fps), last playback" in text
    assert text.index("GPEN-1024") < text.index("Swap (Inswapper128)")
    assert "Tiny" not in text

    monkeypatch.setattr(module.step_times, "playing", lambda: True)
    indicator.refresh()
    assert "last playback" not in indicator.text()

    indicator.set_shown(False)
    assert indicator.isHidden() and not indicator._timer.isActive()
    assert not module.step_times.enabled


def test_many_steps_are_added_up(shown, monkeypatch):
    times = {f"Step {n}": 20.0 - n for n in range(16)}
    monkeypatch.setattr(module.step_times, "read", lambda: (5.0, times))
    text = shown.indicator.current_text()
    assert "Step 13" in text and "Step 14" not in text
    assert "11.0&nbsp;&nbsp;</td><td>Smaller steps" in text


def test_it_stays_on_the_right_below_the_profile(shown):
    indicator = shown.indicator
    indicator.set_shown(True)
    assert "play or record" in indicator.text()
    assert (indicator.x() + indicator.width(), indicator.y()) == (792, 8)
    shown.parent.resize(1000, 600)
    shown.below.show()
    indicator.place()
    assert (indicator.x() + indicator.width(), indicator.y()) == (992, 56)


def test_the_bench_button_leaves_the_picture_on_pause_alone(qapp, monkeypatch):
    computed = []
    monkeypatch.setattr(
        actions.common_widget_actions, "refresh_frame", lambda *_: computed.append(1)
    )
    host = QtWidgets.QWidget()
    host.verticalLayoutMediaControls = QtWidgets.QVBoxLayout(host)
    host.horizontalLayoutMediaButtons = QtWidgets.QHBoxLayout()
    host.verticalLayoutMediaControls.addLayout(host.horizontalLayoutMediaButtons)
    host.videoSeekSlider = QtWidgets.QSlider(host)
    host.dropped_frames = set()
    host.video_processor = SimpleNamespace(
        processing=False, is_processing_segments=False
    )
    host.step_times_indicator = module.StepTimesIndicator(host)
    actions.add_scan_review_controls(host)
    try:
        assert not host.stepTimesButton.isChecked()
        host.stepTimesButton.click()
        assert module.step_times.enabled
        host.stepTimesButton.click()
        assert not module.step_times.enabled
        assert not computed
    finally:
        host.step_times_indicator.set_shown(False)
        host.close()
