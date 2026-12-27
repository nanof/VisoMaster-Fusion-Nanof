"""Frames decoded in VRAM must act like the RGB arrays that they replace."""

import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

import app.helpers.miscellaneous as misc_helpers
from app.helpers.gpu_frame import GpuFrame
from app.processors.video_processor import VideoProcessor
from app.processors.workers.frame_worker import FrameWorker

RGB = np.random.default_rng(0).integers(0, 256, (270, 480, 3), dtype=np.uint8)


def _tensor():
    return torch.from_numpy(RGB.copy()).permute(2, 0, 1).contiguous()


class _Capture:
    is_gpu_backed = True

    def read_gpu(self, rotation=0, target_height=None):
        return True, _tensor()


def test_gives_the_same_pixels_as_the_array():
    frame = GpuFrame(_tensor())
    assert frame.shape == RGB.shape
    np.testing.assert_array_equal(frame.rgb(), RGB)
    np.testing.assert_array_equal(frame.bgr(), RGB[..., ::-1])
    np.testing.assert_array_equal(frame.region(10, 90, 20, 200), RGB[10:90, 20:200])
    np.testing.assert_array_equal(frame.every(4), RGB[::4, ::4])


def test_painting_on_a_copy_keeps_the_original():
    frame = GpuFrame(_tensor())
    frame.copy_tensor("cpu")[:] = 0
    np.testing.assert_array_equal(frame.rgb(), RGB)


def test_read_frame_keeps_the_frame_in_vram_only_when_asked():
    ok, frame = misc_helpers.read_frame(_Capture(), 0, keep_on_gpu=True)
    assert ok and isinstance(frame, GpuFrame)
    np.testing.assert_array_equal(frame.rgb(), RGB)
    ok, frame = misc_helpers.read_frame(_Capture(), 0)
    assert ok and isinstance(frame, np.ndarray)


def test_read_frame_gives_an_array_to_the_input_upscaler():
    ok, frame = misc_helpers.read_frame(
        _Capture(),
        0,
        540,
        upscaler=lambda bgr, w, h: cv2.resize(bgr, (w, h)),
        keep_on_gpu=True,
    )
    assert ok and isinstance(frame, np.ndarray) and frame.shape[0] == 540


def _processor(**state):
    vp = VideoProcessor.__new__(VideoProcessor)
    vars(vp).update(
        feeder_control={},
        feeder_parameters={},
        _feeder_ui_swap_enabled=True,
        _feeder_ui_edit_enabled=False,
        _feeder_ui_face_compare=False,
        _feeder_ui_face_mask=False,
        main_window=SimpleNamespace(models_processor=SimpleNamespace(device="cuda")),
    )
    vars(vp).update(state)
    return vp


def test_frames_stay_in_vram_only_when_detection_uses_them(monkeypatch):
    monkeypatch.delenv("VISIOMASTER_DISABLE_GPU_INPUT", raising=False)
    assert _processor()._keep_input_on_gpu()
    assert not _processor(_feeder_ui_swap_enabled=False)._keep_input_on_gpu()
    assert not _processor(
        feeder_control={"VR180ModeEnableToggle": True}
    )._keep_input_on_gpu()
    cpu = SimpleNamespace(models_processor=SimpleNamespace(device="cpu"))
    assert not _processor(main_window=cpu)._keep_input_on_gpu()
    monkeypatch.setenv("VISIOMASTER_DISABLE_GPU_INPUT", "1")
    assert not _processor()._keep_input_on_gpu()


def test_scene_cut_histogram_is_the_same():
    histograms = []
    for frame in (RGB, GpuFrame(_tensor())):
        vp = _processor(_scene_cut_hist_prev=None)
        vp.maybe_note_scene_cut_for_arcface(frame, 1, {})
        histograms.append(vp._scene_cut_hist_prev)
    assert histograms[0] is not None
    np.testing.assert_array_equal(*histograms)


def test_detection_region_is_the_same():
    faces = [{"bbox": [100, 60, 180, 150]}]
    array, origin = VideoProcessor._track_guided_roi_crop(RGB, faces, 55)
    tensor, gpu_origin = VideoProcessor._track_guided_roi_crop(
        GpuFrame(_tensor()), faces, 55
    )
    assert origin == gpu_origin and array.size < RGB.size
    np.testing.assert_array_equal(tensor.permute(1, 2, 0).numpy(), array)


@pytest.mark.parametrize("make", [lambda: RGB, lambda: GpuFrame(_tensor())])
def test_a_cancelled_worker_returns_the_original_frame(make):
    worker = FrameWorker.__new__(FrameWorker)
    worker.frame = make()
    stop = threading.Event()
    stop.set()
    np.testing.assert_array_equal(worker.process_frame({}, stop), RGB[..., ::-1])


def _keep_busy():
    busy = torch.rand(4096, 4096, device="cuda")
    for _ in range(20):
        busy = busy @ busy
        busy /= busy.max()


@pytest.mark.gpu
def test_a_frame_is_not_read_before_it_is_finished():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    feeder, worker = torch.cuda.Stream(), torch.cuda.Stream()
    pixels = torch.zeros((3, 2160, 3840), dtype=torch.uint8, device="cuda")
    torch.cuda.synchronize()
    with torch.cuda.stream(feeder):
        _keep_busy()  # As when read_frame() resizes the frame.
        frame = GpuFrame(pixels.fill_(7))
    with torch.cuda.stream(worker):
        copy = frame.copy_tensor("cuda:0")
    torch.cuda.synchronize()
    assert int(copy.min()) == 7


@pytest.mark.gpu
def test_the_next_frame_does_not_overwrite_one_that_is_being_resized():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    decoder, feeder = torch.cuda.Stream(), torch.cuda.Stream()
    values = iter((10, 10, 10, 200))

    class Capture:
        is_gpu_backed = True

        def read_gpu(self, rotation=0, target_height=None):
            with torch.cuda.stream(decoder):
                frame = torch.full(
                    (3, 2160, 3840), next(values), dtype=torch.uint8, device="cuda"
                )
            decoder.synchronize()
            return True, frame

    capture = Capture()

    def read():
        return misc_helpers.read_frame(
            capture, 0, 720, upscaler=lambda *_: None, keep_on_gpu=True
        )[1]

    torch.cuda.empty_cache()
    with torch.cuda.stream(feeder):
        _keep_busy()
        read(), read()  # Allocating new VRAM would wait for the GPU: reuse this.
        torch.cuda.synchronize()
        _keep_busy()
        first, second = read(), read()
    assert first.shape == second.shape == (720, 1280, 3)
    assert (int(first.rgb().max()), int(second.rgb().min())) == (10, 200)


@pytest.mark.gpu
def test_vram_is_not_reused_while_another_stream_reads_the_frame():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    decoder, worker = torch.cuda.Stream(), torch.cuda.Stream()
    size = (3, 2160, 3840)
    with torch.cuda.stream(decoder):
        frame = GpuFrame(torch.full(size, 7, dtype=torch.uint8, device="cuda"))
    decoder.synchronize()
    with torch.cuda.stream(worker):
        _keep_busy()  # The copy waits behind this.
        copy = frame.copy_tensor("cuda:0")
    del frame
    with torch.cuda.stream(decoder):
        torch.full(size, 9, dtype=torch.uint8, device="cuda")
    torch.cuda.synchronize()
    assert int(copy.min()) == int(copy.max()) == 7
