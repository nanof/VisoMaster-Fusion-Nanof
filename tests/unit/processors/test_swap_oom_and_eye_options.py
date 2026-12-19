"""Out-of-VRAM recovery, the global mean-eyes toggle and the eyes openness bias."""

import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from app.processors.frame_edits import FrameEdits
from app.processors.workers.frame_worker import FrameWorker


def _worker():
    return SimpleNamespace(
        models_processor=MagicMock(),
        main_window=MagicMock(spec=["display_toast_signal"]),
    )


@pytest.mark.parametrize(
    "exc",
    [
        torch.cuda.OutOfMemoryError("CUDA out of memory."),
        RuntimeError("bfc_arena.cc:376 Failed to allocate memory for requested buffer"),
    ],
)
def test_oom_frees_memory_and_warns_once(exc):
    worker = _worker()
    FrameWorker._recover_from_swap_oom(worker, exc)
    FrameWorker._recover_from_swap_oom(worker, exc)
    assert worker.models_processor.request_ort_arena_shrink.call_count == 2
    worker.main_window.display_toast_signal.emit.assert_called_once()


def test_other_errors_do_not_warn():
    worker = _worker()
    FrameWorker._recover_from_swap_oom(worker, ValueError("shape mismatch"))
    worker.models_processor.request_ort_arena_shrink.assert_not_called()
    worker.main_window.display_toast_signal.emit.assert_not_called()


def test_eye_bias_only_moves_the_target_and_never_below_zero():
    ratio = torch.tensor([[0.30, 0.31, 0.20]])
    raised = FrameEdits._bias_target_eye_ratio(ratio, 0.1)
    closed = FrameEdits._bias_target_eye_ratio(ratio, -0.3)
    assert raised.tolist()[0] == pytest.approx([0.30, 0.31, 0.30])
    assert closed.tolist()[0] == pytest.approx([0.30, 0.31, 0.0])
    assert ratio.tolist()[0] == pytest.approx([0.30, 0.31, 0.20])


def test_mean_eyes_is_never_read_from_face_parameters():
    source = inspect.getsource(FrameEdits)
    assert 'parameters.get("LandmarkMeanEyesToggle"' not in source
    for name in ("apply_face_expression_restorer", "apply_perform_recast"):
        assert "control" in inspect.signature(getattr(FrameEdits, name)).parameters
