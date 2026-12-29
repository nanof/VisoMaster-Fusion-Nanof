"""A cancelled TensorRT build must not start again until the user asks for something."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.processors import models_processor
from app.processors.models_processor import ModelsProcessor
from app.ui.widgets.actions import common_actions, video_control_actions

MODEL = "Inswapper128"


@pytest.fixture
def processor():
    mp = MagicMock()
    mp._probe_pumping = False
    mp._cancelled_builds = set()
    mp._build_cancel_event = threading.Event()
    mp._trt_build_session_count = 0
    mp._ort_session_storage_key = lambda name: name
    mp.models = {}
    mp.models_trt = {}
    mp._model_pending_unload_mono = {}
    mp.models_path = {MODEL: "a.onnx", "GFPGAN-1024": "b.onnx"}
    mp.provider_name = "TensorRT"
    mp._ensure_trt_ready_onnx = mp._ensure_dynamic_batch_onnx = lambda name, path: path
    mp._providers_for_onnx_model = lambda name: ["TensorrtExecutionProvider"]
    mp._trt_ep_options_for_physical = lambda index: {}
    mp._session_phys_for_ort_load = lambda: 0
    mp._check_tensorrt_cache = lambda *args, **kwargs: False
    mp._build_time_store.expected_seconds = lambda name: None
    mp.main_window.control = {}
    mp.started = []

    def build(*args, **kwargs):
        mp.started.append(args[4])
        # A cancel left over from the previous build would stop this one at once.
        assert not mp._build_cancel_event.is_set()
        mp._build_cancel_event.set()
        raise models_processor._TrtBuildCancelled("cancelled")

    mp._run_build_probe = build
    mp.load = lambda name=MODEL: ModelsProcessor.load_model(mp, name)
    mp.forget_cancelled_builds = lambda: ModelsProcessor.forget_cancelled_builds(mp)
    return mp


def test_frames_do_not_start_a_cancelled_build_again(processor):
    for _ in range(3):
        assert processor.load() is None
    assert processor.started == [MODEL]


def test_another_model_can_still_be_built(processor):
    processor.load()
    processor.load("GFPGAN-1024")
    assert processor.started == [MODEL, "GFPGAN-1024"]


def test_the_build_starts_again_when_the_user_asks(processor):
    processor.load()
    processor.forget_cancelled_builds()
    processor.load()
    assert processor.started == [MODEL, MODEL]


def test_asking_does_not_wait_for_a_build_in_progress(processor):
    """The build holds the lock; the window must stay free for its Cancel button."""
    processor.model_lock = threading.Lock()
    with processor.model_lock:
        processor.forget_cancelled_builds()


@pytest.mark.parametrize(
    "name, old, new, allowed",
    [
        ("SwapModelSelection", "A", "B", True),
        ("SwapModelSelection", "A", "A", False),
        ("FaceRestorerEnableToggle", False, True, True),
        ("FaceRestorerEnableToggle", True, False, False),
        ("BorderBottomSlider", 10, 11, False),
        ("OutputMediaFolder", "a", "b", False),
    ],
)
def test_which_changes_allow_the_build(name, old, new, allowed):
    window = SimpleNamespace(models_processor=MagicMock())
    common_actions._allow_cancelled_builds(window, name, old, new)
    assert window.models_processor.forget_cancelled_builds.called is allowed


@pytest.mark.parametrize("resumed", [False, True])
def test_play_allows_the_build_but_going_on_after_a_seek_does_not(monkeypatch, resumed):
    monkeypatch.setattr(
        video_control_actions, "set_play_button_icon_to_stop", lambda window: None
    )
    window = SimpleNamespace(
        models_processor=MagicMock(),
        video_processor=MagicMock(
            file_type="video",
            processing=False,
            current_frame_number=3,
            max_frame_number=9,
        ),
    )
    video_control_actions.play_video(window, True, resumed=resumed)
    window.video_processor.process_video.assert_called_once_with()
    assert window.models_processor.forget_cancelled_builds.called is not resumed
