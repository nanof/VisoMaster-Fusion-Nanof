from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

# The real module: stubbing its imports in sys.modules went stale every time
# main_ui gained a dependency.
from app.ui import main_ui


def test_escape_exits_theatre_mode_directly_when_combined_mode_is_enabled(monkeypatch):
    theatre_toggle = MagicMock()
    fullscreen_toggle = MagicMock()
    monkeypatch.setattr(
        main_ui.video_control_actions, "toggle_theatre_mode", theatre_toggle
    )
    monkeypatch.setattr(
        main_ui.video_control_actions, "view_fullscreen", fullscreen_toggle
    )

    main_window = SimpleNamespace(
        control={"TheatreModeUsesFullscreenToggle": True},
        is_theatre_mode=True,
        isFullScreen=lambda: True,
    )
    event = SimpleNamespace(key=lambda: main_ui.QtCore.Qt.Key_Escape)

    main_ui.MainWindow.keyPressEvent(main_window, event)

    theatre_toggle.assert_called_once_with(main_window)
    fullscreen_toggle.assert_not_called()


def test_escape_keeps_existing_fullscreen_behavior_when_combined_mode_is_disabled(
    monkeypatch,
):
    theatre_toggle = MagicMock()
    fullscreen_toggle = MagicMock()
    monkeypatch.setattr(
        main_ui.video_control_actions, "toggle_theatre_mode", theatre_toggle
    )
    monkeypatch.setattr(
        main_ui.video_control_actions, "view_fullscreen", fullscreen_toggle
    )

    main_window = SimpleNamespace(
        control={"TheatreModeUsesFullscreenToggle": False},
        is_theatre_mode=True,
        isFullScreen=lambda: True,
    )
    event = SimpleNamespace(key=lambda: main_ui.QtCore.Qt.Key_Escape)

    main_ui.MainWindow.keyPressEvent(main_window, event)

    fullscreen_toggle.assert_called_once_with(main_window)
    theatre_toggle.assert_not_called()


def test_arrow_keys_seek_twenty_seconds_when_focus_is_not_text_input(monkeypatch):
    seek = MagicMock()
    monkeypatch.setattr(main_ui.video_control_actions, "seek_video_by_seconds", seek)
    monkeypatch.setattr(main_ui.video_control_actions, "ARROW_SEEK_SECONDS", 20.0)

    main_window = SimpleNamespace(
        _focus_blocks_media_arrow_seek=staticmethod(lambda: False),
    )

    main_ui.MainWindow._on_media_arrow_seek_shortcut(main_window, -20.0)
    main_ui.MainWindow._on_media_arrow_seek_shortcut(main_window, 20.0)

    assert seek.call_args_list == [
        ((main_window, -20.0),),
        ((main_window, 20.0),),
    ]


def test_arrow_keys_do_not_seek_when_focus_is_text_input(monkeypatch):
    seek = MagicMock()
    monkeypatch.setattr(main_ui.video_control_actions, "seek_video_by_seconds", seek)

    main_window = SimpleNamespace(
        _focus_blocks_media_arrow_seek=staticmethod(lambda: True),
    )

    main_ui.MainWindow._on_media_arrow_seek_shortcut(main_window, 20.0)

    seek.assert_not_called()


def test_x_key_reshuffles_random_assignments(monkeypatch):
    reshuffle = MagicMock(return_value=True)
    monkeypatch.setattr(
        main_ui.video_control_actions, "reshuffle_random_target_match", reshuffle
    )

    main_window = SimpleNamespace()
    event = SimpleNamespace(
        key=lambda: main_ui.QtCore.Qt.Key_X,
        accept=MagicMock(),
    )

    main_ui.MainWindow.keyPressEvent(main_window, event)

    reshuffle.assert_called_once_with(main_window)
    event.accept.assert_called_once()
