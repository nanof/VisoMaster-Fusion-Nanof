"""Job batches: embeddings of every tab, load failures and main-thread stops.

Uses real Qt: the thread a queued signal lands on is what is being tested.
"""

import json
import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
if isinstance(QtWidgets, MagicMock):
    pytest.skip("PySide6 is stubbed in this process", allow_module_level=True)

from app.ui.widgets.actions import common_actions  # noqa: E402, F401
from app.ui.widgets.actions import job_manager_actions as jobs  # noqa: E402
from app.ui.widgets.actions import list_view_actions  # noqa: E402

if isinstance(list_view_actions, MagicMock):
    pytest.skip("UI actions are stubbed in this process", allow_module_level=True)


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def window(tmp_path):
    (tmp_path / "jobs").mkdir()
    (tmp_path / "jobs" / "one.json").write_text("{}")
    return MagicMock(project_root_path=tmp_path)


def _run(app, processor, timeout=10.0):
    finished = []
    processor.all_jobs_done_signal.connect(lambda: finished.append(1))
    processor.start()
    deadline = time.monotonic() + timeout
    while processor.isRunning() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
    assert processor.wait(1000)
    app.processEvents()
    return len(finished)


def _processor(window, monkeypatch):
    processor = jobs.JobProcessor(window, jobs_to_process=["one"])

    def analyze():
        processor.job_data_list = [{"job_name_internal": "one"}]
        return {}

    monkeypatch.setattr(processor, "_analyze_job_batch", analyze)
    failures = []
    processor.job_failed_signal.connect(lambda *args: failures.append(args))
    return processor, failures


def test_master_load_error_fails_the_batch(app, window, monkeypatch):
    processor, failures = _processor(window, monkeypatch)

    def load(_data):
        processor.master_assets_load_error = "broken media"
        processor.master_assets_loaded_event.set()

    processor.load_master_assets_signal.connect(load)
    assert _run(app, processor) == 1
    assert not processor.batch_succeeded
    assert len(failures) == 1 and "broken media" in failures[0][1]


def test_settings_load_error_never_starts_recording(app, window, monkeypatch):
    processor, failures = _processor(window, monkeypatch)
    trigger = MagicMock()
    monkeypatch.setattr(processor, "_trigger_and_wait_for_processing", trigger)
    processor.load_master_assets_signal.connect(
        lambda _: processor.master_assets_loaded_event.set()
    )

    def load(_data):
        processor.job_settings_load_error = "bad settings"
        processor.job_settings_loaded_event.set()

    processor.load_job_settings_signal.connect(load)
    assert _run(app, processor) == 1
    trigger.assert_not_called()
    assert not processor.batch_succeeded
    assert failures[0][0] == "one" and "bad settings" in failures[0][1]
    assert (window.project_root_path / "jobs" / "one.json").exists()


@pytest.mark.parametrize("outcome", ["timeout", "crash"])
def test_every_exit_reports_completion_once(app, window, monkeypatch, outcome):
    processor, failures = _processor(window, monkeypatch)
    if outcome == "timeout":
        processor.MASTER_ASSETS_LOAD_TIMEOUT = 0.05
    else:
        monkeypatch.setattr(
            processor, "_analyze_job_batch", MagicMock(side_effect=OSError("disk"))
        )
    assert _run(app, processor) == 1
    assert not processor.batch_succeeded and len(failures) == 1


def test_stop_request_runs_on_the_main_thread(app, window, monkeypatch):
    """Wired by start_job_processor itself, emitted from the worker thread."""
    threads = []
    window.job_processor = None
    window.buttonMediaRecord.isChecked.return_value = True
    window.video_processor.stop_processing.side_effect = lambda: threads.append(
        threading.current_thread()
    )
    for name in (
        "_serialize_job_data",
        "update_job_manager_buttons",
        "handle_batch_completion",
    ):
        monkeypatch.setattr(jobs, name, MagicMock())
    monkeypatch.setattr(jobs, "QMessageBox", MagicMock())

    def batch(self):
        self.stop_processing_signal.emit(True)

    monkeypatch.setattr(jobs.JobProcessor, "_process_batch", batch)
    jobs.start_job_processor(window, ["one"])
    processor = window.job_processor
    assert isinstance(processor, jobs.JobProcessor)
    assert processor.wait(5000)
    app.processEvents()
    assert threads == [threading.main_thread()]
    window.buttonMediaRecord.toggle.assert_called_once()


def test_job_keeps_embeddings_of_inactive_tabs(window, monkeypatch):
    def card(name):
        return SimpleNamespace(
            embedding_name=name, embedding_store={"arc": np.ones(2)}, kv_map=None
        )

    active, hidden = card("active"), card("hidden")
    window.merged_embeddings = {"a": active}
    for name in ("target_faces", "input_faces", "target_videos", "markers", "control"):
        setattr(window, name, {})
    state = {"tabs": ["one", "two"]}
    monkeypatch.setattr(
        list_view_actions,
        "get_all_merged_embeddings",
        lambda _: {"a": active, "b": hidden},
    )
    monkeypatch.setattr(list_view_actions, "get_embedding_tabs_state", lambda _: state)
    data = jobs._serialize_job_data(window)
    assert set(data["embeddings_data"]) == {"a", "b"}
    assert data["embedding_tabs_state"] == state
    json.dumps(data["embeddings_data"])
