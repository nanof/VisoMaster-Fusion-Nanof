"""The embedding editor keeps the extra fields (kv_map...) of every entry."""

from __future__ import annotations

import json
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from app.ui.widgets import advanced_embedding_editor as editor  # noqa: E402

ENTRIES = [
    {"name": "Íñigo", "embedding_store": {"m": [0.1, 0.2]}, "kv_map": "a.pt"},
    {"name": "B", "embedding_store": {"m": [0.3, 0.4]}},
]


@pytest.fixture
def gui(tmp_path, monkeypatch):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(editor.QMessageBox, name, lambda *a, **k: None)
    source = tmp_path / "in.json"
    source.write_text(json.dumps(ENTRIES), encoding="utf-8")
    window = editor.EmbeddingGUI()
    loader = editor.FileLoader([str(source)])
    loader.finished.connect(window.on_loading_finished)
    window.worker, window.current_load_mode = loader, "replace"
    loader.run()
    yield window
    window.close()
    app.processEvents()


def _saved(gui, tmp_path):
    out = tmp_path / "out.json"
    gui._write_to_file(str(out), gui.embedding_data)
    return json.loads(out.read_text(encoding="utf-8"))


def test_load_and_save_round_trip_keeps_extra_fields(gui, tmp_path):
    assert _saved(gui, tmp_path) == ENTRIES


def test_undo_and_redo_restore_the_metadata(gui, tmp_path):
    gui._save_state_for_undo()
    del gui.embedding_data["Íñigo"]
    gui.embedding_metadata.pop("Íñigo")
    assert _saved(gui, tmp_path) == ENTRIES[1:]
    gui.undo()
    assert _saved(gui, tmp_path) == ENTRIES
    gui.redo()
    assert _saved(gui, tmp_path) == ENTRIES[1:]
