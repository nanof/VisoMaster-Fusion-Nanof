"""Seek-bar thumbnail track must ignore results from a cancelled worker."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtGui, QtWidgets

from app.ui.widgets.actions.video_seek_actions import ThumbnailTrackWidget


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _fake_track(current_worker, sender):
    return SimpleNamespace(
        worker=current_worker,
        thumbnail_cache={},
        sender=lambda: sender,
        update=lambda: None,
    )


def test_thumbnail_from_stale_worker_is_dropped(qapp):
    del qapp
    track = _fake_track(current_worker=object(), sender=object())
    ThumbnailTrackWidget.on_thumbnail_ready(
        track, 10, QtGui.QImage(4, 4, QtGui.QImage.Format.Format_RGB888)
    )
    assert track.thumbnail_cache == {}


def test_thumbnail_from_current_worker_is_cached(qapp):
    del qapp
    worker = object()
    track = _fake_track(current_worker=worker, sender=worker)
    ThumbnailTrackWidget.on_thumbnail_ready(
        track, 10, QtGui.QImage(4, 4, QtGui.QImage.Format.Format_RGB888)
    )
    assert 10 in track.thumbnail_cache
