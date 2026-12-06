"""Folder watcher drops target cards whose files are gone, and Face Editor steps."""

import ast
import os
from types import SimpleNamespace

from app.ui.widgets.actions.list_view_actions import (
    _prune_missing_auto_loaded_target_media,
    _remove_subfolder_target_media,
)


class _List:
    def __init__(self, buttons):
        self.buttons = list(buttons)

    def count(self):
        return len(self.buttons)

    def item(self, index):
        return index

    def itemWidget(self, index):
        return self.buttons[index]

    def takeItem(self, index):
        self.buttons.pop(index)

    def setUpdatesEnabled(self, _enabled):
        return None


def _button(path, media_id, webcam=False):
    return SimpleNamespace(
        media_path=path,
        media_id=media_id,
        is_webcam=webcam,
        deleteLater=lambda: None,
    )


def _window(buttons):
    return SimpleNamespace(
        targetVideosList=_List(buttons),
        target_videos={button.media_id: button for button in buttons},
        selected_video_button=None,
        _target_folder_seen_paths=set(),
        _target_folder_loading_paths=set(),
        placeholder_update_signal=None,
    )


def _norm(path) -> str:
    return os.path.normcase(os.path.abspath(path))


def test_prune_drops_a_loaded_file_that_is_no_longer_on_disk(tmp_path):
    folder = tmp_path / "media"
    folder.mkdir()
    kept = folder / "kept.mp4"
    kept.write_bytes(b"x")
    present = _button(str(kept), "keep")
    missing = _button(str(folder / "gone.mp4"), "gone")
    webcam = _button(str(folder / "cam"), "cam", webcam=True)
    window = _window([present, missing, webcam])

    _prune_missing_auto_loaded_target_media(window, str(folder), {_norm(kept)})

    ids = [button.media_id for button in window.targetVideosList.buttons]
    assert ids == ["keep", "cam"]
    assert "gone" not in window.target_videos


def test_turning_recursion_off_drops_only_nested_files(tmp_path):
    folder = tmp_path / "media"
    nested = folder / "sub"
    nested.mkdir(parents=True)
    root_file = _button(str(folder / "root.mp4"), "root")
    nested_file = _button(str(nested / "nested.mp4"), "nested")
    window = _window([root_file, nested_file])
    window._target_folder_seen_paths = {_norm(folder / "root.mp4"), _norm(nested / "nested.mp4")}

    _remove_subfolder_target_media(window, str(folder))

    ids = [button.media_id for button in window.targetVideosList.buttons]
    assert ids == ["root"]
    assert "nested" not in window.target_videos
    assert _norm(nested / "nested.mp4") not in window._target_folder_seen_paths


def test_face_editor_scroll_steps_are_whole_units():
    source = open("app/ui/widgets/face_editor_layout_data.py", encoding="utf-8").read()
    found: dict[str, object] = {}

    class Visitor(ast.NodeVisitor):
        def __init__(self):
            self.owner = None

        def visit_Dict(self, node):
            previous = self.owner
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and isinstance(value, ast.Dict):
                    self.owner = key.value
                    self.visit(value)
                    self.owner = previous
                elif (
                    isinstance(key, ast.Constant)
                    and key.value == "step"
                    and isinstance(value, ast.Constant)
                ):
                    found[self.owner] = value.value
                else:
                    self.visit(value)
            self.owner = previous

    Visitor().visit(ast.parse(source))
    for name in (
        "MouthPursingDecimalSlider",
        "EyeWinkDecimalSlider",
        "EyeBrowsDirectionDecimalSlider",
        "EyeGazeHorizontalDecimalSlider",
        "EyeGazeVerticalDecimalSlider",
    ):
        assert found[name] == 1, name
