"""RCT colour transfer of DFM swaps: RGB order and masked statistics."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from app.processors.utils import faceutil
from app.processors.utils.dfm_model import DFMModel


def _lab_means(hwc: torch.Tensor, inside: torch.Tensor) -> torch.Tensor:
    lab = faceutil.rgb_to_lab(hwc.permute(2, 0, 1), False)
    return lab[:, inside].mean(dim=1)


def _scene():
    torch.manual_seed(0)
    inside = torch.zeros((64, 64), dtype=torch.bool)
    inside[16:48, 16:48] = True
    noise = (torch.rand((64, 64, 1)) - 0.5) * 0.12
    swap = torch.tensor([0.45, 0.45, 0.50]) + noise
    target = torch.tensor([0.75, 0.50, 0.40]) + noise
    # Very different background: it must not leak into the face statistics.
    target[~inside] = torch.tensor([0.05, 0.10, 0.60])
    return swap, target, inside


def test_rct_matches_the_target_face_and_ignores_the_background():
    swap, target, inside = _scene()
    mask = inside.float()[None, ..., None]
    out = DFMModel.__new__(DFMModel).rct(swap[None], target[None], mask, mask, 0.3)[0]
    torch.testing.assert_close(
        _lab_means(out, inside), _lab_means(target, inside), atol=1.0, rtol=0
    )


def test_rct_with_an_empty_mask_stays_finite():
    swap, target, _ = _scene()
    empty = torch.zeros((1, 64, 64, 1))
    out = DFMModel.__new__(DFMModel).rct(swap[None], target[None], empty, empty, 0.3)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("rct", [False, True])
def test_convert_returns_rgb(monkeypatch, rct):
    """A model that returns its (BGR) input must give the RGB image back."""
    _, target, _ = _scene()
    height, width, _ = target.shape
    model = DFMModel.__new__(DFMModel)
    model.device, model._model_type = "cpu", 1
    model._input_height, model._input_width = height, width

    class Binding:
        def bind_input(self, buffer_ptr, **_):
            pass

        def bind_output(self, name, device_type, device_id):
            pass

        def synchronize_outputs(self):
            pass

    names = ("mask", "celeb", "celeb_mask")
    model._sess = SimpleNamespace(
        io_binding=Binding,
        get_outputs=lambda: [
            SimpleNamespace(name=n, shape=[1, "h", "w", 1]) for n in names
        ],
    )
    model._ort_run_with_iobinding = lambda *_: None
    monkeypatch.setattr(
        "app.processors.utils.dfm_model.session_declared_numpy_dtype_for_name",
        lambda *_a, **_k: "float32",
    )
    monkeypatch.setattr(
        "app.processors.utils.dfm_model._numpy_scalar_type_to_torch_dtype",
        lambda _t: torch.float32,
    )
    ones = torch.ones((1, height, width, 1))
    model._collect_dynamic_outputs = lambda *_: [
        ones,
        target[None][..., [2, 1, 0]].clone(),
        ones.clone(),
    ]
    out, _, _ = model.convert(target.permute(2, 0, 1).clone(), rct=rct)
    torch.testing.assert_close(out, target, atol=0.02, rtol=0)
