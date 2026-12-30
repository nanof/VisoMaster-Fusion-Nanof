"""Settings that used to be read under a wrong name or from the wrong place."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from app.processors import video_processor as vp_module
from app.processors.models_processor import ModelsProcessor
from app.processors.video_processor import VideoProcessor
from app.processors.workers import frame_worker as fw_module
from app.processors.workers.frame_worker import FrameWorker

HYSTERESIS = {
    "PerformanceSwapperAutoresHysteresisEnableToggle": True,
    "PerformanceSwapperAutoresMotionEmaDecimalSlider": 0.35,
}


# --- Webcam ---


def _webcam_processor(button):
    vp = VideoProcessor.__new__(VideoProcessor)
    vp.main_window = SimpleNamespace(selected_video_button=button, control={})
    vp.file_type = "webcam"
    vp.processing = False
    vp.media_capture = None
    vp.webcam_index = 0
    vp._wait_if_async_stop_pending = lambda: None
    return vp


@pytest.mark.parametrize(
    ("button", "camera"),
    [
        (SimpleNamespace(is_webcam=True, webcam_index=2, webcam_backend=0), 2),
        (SimpleNamespace(is_webcam=False, webcam_index=-1, webcam_backend=-1), 0),
        (False, 0),
    ],
)
def test_webcam_opens_the_selected_camera(monkeypatch, button, camera):
    opened = []

    def capture(index, *_backend):
        opened.append(index)
        return SimpleNamespace(isOpened=lambda: False)

    monkeypatch.setattr(vp_module.cv2, "VideoCapture", capture)
    monkeypatch.setattr(
        vp_module.video_control_actions, "reset_media_buttons", lambda _window: None
    )
    vp = _webcam_processor(button)
    vp.process_webcam()

    assert opened == [camera]
    assert vp.webcam_index == camera  # reopened after a stop


# --- Automatic swapper resolution ---


def _worker(shared, control, single_frame=False):
    worker = FrameWorker.__new__(FrameWorker)
    worker.models_processor = SimpleNamespace(
        get_effective_torch_device=lambda: "cpu",
        calc_inswapper_latent=lambda _e: np.ones((1, 512), dtype=np.float32),
    )
    worker.video_processor = SimpleNamespace(swapper_autores_dim_by_track=shared)
    worker.local_control_state_from_feeder = control
    worker.is_single_frame = single_frame
    worker._store_raw_source_latent_in_cache = lambda *_a: None
    worker._apply_likeness = lambda latent, *_a: latent
    worker._note_pipeline_profile_inswapper_dim = lambda *_a: None
    return worker


def _dim(worker, scale, track_id=7):
    embedding = np.ones(512, dtype=np.float32)
    return worker.get_affined_face_dim_and_swapping_latents(
        ("512", "384", "256", "128"),
        "Inswapper128",
        "",
        embedding,
        embedding,
        {"SwapperResSelection": "Auto"},
        False,
        SimpleNamespace(scale=scale),
        swapper_autores_track_id=track_id,
    )[2]


def test_hysteresis_holds_the_resolution_across_workers():
    shared = {}
    first, second = _worker(shared, HYSTERESIS), _worker(shared, HYSTERESIS)

    assert _dim(first, 0.99) == 4
    assert _dim(second, 1.02) == 4  # just past the limit: stays
    assert _dim(first, 1.5) == 3  # clearly past it: changes
    assert _dim(second, 1.02) == 3


@pytest.mark.parametrize(
    ("control", "single_frame", "track_id"),
    [({}, False, 7), (HYSTERESIS, True, 7), (HYSTERESIS, False, -1)],
    ids=["option off", "paused preview", "face not tracked"],
)
def test_no_hysteresis(control, single_frame, track_id):
    worker = _worker({}, control, single_frame)

    assert _dim(worker, 0.99, track_id) == 4
    assert _dim(worker, 1.02, track_id) == 3


# --- Idle unloading ---


def _evicted(models, current, faces=()):
    unloaded = []
    mp = SimpleNamespace(
        main_window=SimpleNamespace(
            control={"ModelEvictIdleMinutesSlider": 5},
            video_processor=SimpleNamespace(processing=False),
            current_widget_parameters=current,
            parameters=dict(enumerate(faces)),
        ),
        model_lock=threading.RLock(),
        models=dict.fromkeys(models, object()),
        _model_pending_unload_mono={},
        _model_last_used_mono=dict.fromkeys(models, time.monotonic() - 3600),
        process_pending_model_unloads=lambda: None,
        unload_model=lambda name, force_immediate: unloaded.append(name),
    )
    mp._selected_swapper_models = lambda: ModelsProcessor._selected_swapper_models(mp)
    ModelsProcessor.evict_idle_onnx_models(mp)
    return set(unloaded)


def test_idle_unloading_keeps_every_selected_swapper():
    models = [
        "Inswapper128",
        "Inswapper128__cuda1",
        "HyperSwapv1",
        "GhostFacev2",
        "CSCS",
        "GFPGANv1.4",
    ]
    face = {
        "SwapModelSelection": "HyperSwap-v1",
        "SecondarySwapperEnableToggle": True,
        "SecondarySwapModelSelection": "GhostFace-v2",
    }

    assert _evicted(models, {"SwapModelSelection": "Inswapper128"}, [face]) == {
        "CSCS",
        "GFPGANv1.4",
    }


def test_idle_unloading_ignores_a_secondary_swapper_that_is_off():
    current = {
        "SwapModelSelection": "SimSwap512-CrossFace",
        "SecondarySwapperEnableToggle": False,
        "SecondarySwapModelSelection": "AlphaFace",
    }

    assert _evicted(["SimSwap512", "CrossFaceSimSwap", "AlphaFace"], current) == {
        "AlphaFace"
    }


# --- VR180 ---


@pytest.mark.parametrize(
    ("vr180", "expected"), [(True, "processed"), (False, "passed through")]
)
def test_vr180_is_processed_with_swap_and_edit_off(monkeypatch, vr180, expected):
    path = []

    def follow(name):
        def record(*_args):
            path.append(name)
            raise RuntimeError(name)  # nothing after the decision matters here

        return record

    off = SimpleNamespace(isChecked=lambda: False)
    worker = FrameWorker.__new__(FrameWorker)
    worker.name = "test"
    worker.frame = np.zeros((4, 8, 3), dtype=np.uint8)
    worker.frame_number = 0
    worker.is_single_frame = False
    worker.worker_stream = None
    worker.stop_event = threading.Event()
    worker.local_control_state_from_feeder = {"VR180ModeEnableToggle": vr180}
    worker.models_processor = SimpleNamespace(uses_cuda_ep_for_thread=lambda: False)
    worker.main_window = SimpleNamespace(
        faceCompareCheckBox=off,
        faceMaskCheckBox=off,
        swapfacesButton=off,
        editFacesButton=off,
        control={},
    )
    worker._maybe_reset_recast_ref_for_timeline_jump = lambda: None
    worker.process_frame = follow("processed")
    monkeypatch.setattr(
        fw_module, "rgb_uint8_to_bgr_contiguous", follow("passed through")
    )
    try:
        worker.process_and_emit_task()
    except Exception:
        pass

    assert path[0] == expected
