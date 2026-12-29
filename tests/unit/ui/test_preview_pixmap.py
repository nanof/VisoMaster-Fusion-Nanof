"""The playback preview is reduced to what the screen shows, without side effects."""

from __future__ import annotations

import gc
import os
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtCore, QtGui, QtWidgets

from app.processors.video_processor import VideoProcessor
from app.ui.widgets.actions import (
    common_actions,
    graphics_view_actions,
    screenshot_actions,
)


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def window(qapp):
    host = QtWidgets.QWidget()
    view = QtWidgets.QGraphicsView(host)
    view.setScene(QtWidgets.QGraphicsScene(host))
    view.resize(800, 450)
    host.show()
    yield SimpleNamespace(
        _host=host,
        graphicsViewFrame=view,
        videoSeekSlider=QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal),
        videoSeekLineEdit=QtWidgets.QLineEdit(),
        video_processor=SimpleNamespace(fps=25.0),
        control={},
    )
    host.deleteLater()


def _frame(width=1920, height=1080, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)


def _bgr(pixmap: QtGui.QPixmap) -> np.ndarray:
    image = pixmap.toImage().convertToFormat(QtGui.QImage.Format.Format_BGR888)
    rows = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), -1)
    return rows[:, : image.width() * 3].reshape(image.height(), -1, 3).copy()


def _load(window, frame) -> None:
    """Show the first frame the way loading a clip does."""
    pixmap = common_actions.get_pixmap_from_frame(window, frame)
    graphics_view_actions.update_graphics_view(window, pixmap, 0, reset_fit=True)


def _processor(window) -> SimpleNamespace:
    return SimpleNamespace(main_window=window)


def _play(window, frame, number=1) -> QtWidgets.QGraphicsPixmapItem:
    VideoProcessor._show_playback_frame(_processor(window), frame, number)
    return graphics_view_actions.get_base_pixmap_item(window)


@pytest.mark.parametrize("width", [64, 101])
def test_full_pixmap_has_the_exact_pixels_and_owns_them(qapp, width):
    frame = _frame(width, 37)
    expected = frame.copy()
    pixmap = common_actions.get_pixmap_from_frame(None, frame)
    frame[:] = 0
    gc.collect()
    np.testing.assert_array_equal(_bgr(pixmap), expected)
    # Non-contiguous input, such as a crop.
    crop = expected[3:20, 5:40]
    np.testing.assert_array_equal(
        _bgr(common_actions.get_pixmap_from_frame(None, crop)), crop
    )


def test_grayscale_frames_still_work(qapp):
    frame = np.arange(64 * 8, dtype=np.uint8).reshape(8, 64, 1)
    pixmap = common_actions.get_pixmap_from_frame(None, frame)
    np.testing.assert_array_equal(_bgr(pixmap)[..., 0], frame[..., 0])


@pytest.mark.parametrize(
    ("size", "scale", "expected"),
    [
        ((3840, 2160), 0.45, (1728, 972)),
        ((3840, 2160), 0.5, (1920, 1080)),
        ((3840, 2160), 0.451, (1744, 981)),
        ((3840, 2160), 0.76, (3840, 2160)),
        ((3840, 2160), 2.0, (3840, 2160)),
        ((3840, 2160), 0.0, (3840, 2160)),
        ((3840, 1606), 0.3, (1920, 803)),
        ((3840, 1606), 0.6, (3840, 1606)),  # only halves keep this shape
        ((1919, 1080), 0.3, (1919, 1080)),
    ],
)
def test_reduced_size_covers_the_screen_and_keeps_the_shape(size, scale, expected):
    result = common_actions._reduced_preview_size(*size, scale)
    assert result == expected
    assert result[0] * size[1] == result[1] * size[0]


def test_playback_is_reduced_without_changing_zoom_or_fit(window):
    view = window.graphicsViewFrame
    frame = _frame()
    _load(window, frame)
    fitted, rect = view.transform(), view.sceneRect()

    item = _play(window, frame)
    assert item.pixmap().width() < 1920 // 2
    assert item.boundingRect() == rect == QtCore.QRectF(0, 0, 1920, 1080)
    assert view.transform() == fitted

    # A mild zoom sharpens the next frame; a close one uses every pixel.
    view.scale(1.5, 1.5)
    zoomed, before = view.transform(), item.pixmap().width()
    assert before < _play(window, frame, 2).pixmap().width() < 1920
    view.scale(3.0, 3.0)
    zoomed = view.transform()
    item = _play(window, frame, 3)
    assert item.pixmap().devicePixelRatio() == 1.0
    np.testing.assert_array_equal(_bgr(item.pixmap()), frame)
    assert view.transform() == zoomed
    assert item.boundingRect() == rect


def test_a_smaller_clip_after_a_reduced_one_is_not_enlarged(window):
    _load(window, _frame())
    item = _play(window, _frame())
    assert item.pixmap().devicePixelRatio() < 1.0
    small = _frame(*item.pixmap().size().toTuple())
    graphics_view_actions.update_graphics_view(
        window, common_actions.get_pixmap_from_frame(window, small), 3
    )
    np.testing.assert_array_equal(_bgr(item.pixmap()), small)


def test_screenshot_while_playing_has_every_pixel(window):
    frame = _frame()
    _load(window, _frame(seed=9))
    item = _play(window, frame)
    assert item.pixmap().devicePixelRatio() < 1.0
    shot = screenshot_actions._capture_live_frame_pixmap(window)
    np.testing.assert_array_equal(_bgr(shot), frame)


def test_stopping_shows_the_last_frame_with_every_pixel(window):
    _load(window, _frame())
    last = _frame(seed=5)
    item = _play(window, last, 2)
    rect, view = item.boundingRect(), window.graphicsViewFrame.transform()
    assert item.pixmap().devicePixelRatio() < 1.0
    VideoProcessor._restore_full_preview(_processor(window))
    np.testing.assert_array_equal(_bgr(item.pixmap()), last)
    assert item.boundingRect() == rect
    assert window.graphicsViewFrame.transform() == view


def test_stopping_without_a_frame_does_nothing(window):
    VideoProcessor._restore_full_preview(_processor(window))
    assert graphics_view_actions.get_base_pixmap_item(window) is None
