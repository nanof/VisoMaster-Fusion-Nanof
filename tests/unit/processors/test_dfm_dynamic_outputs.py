"""DFM models whose output H/W are symbolic (PyTorch DFL exports)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from app.processors.utils.dfm_model import DFMModel  # noqa: E402


def _write_model(path, dynamic: bool) -> str:
    size = ["h", "w"] if dynamic else [32, 32]
    inits = [
        numpy_helper.from_array(np.array(value, dtype), name)
        for name, value, dtype in (
            ("start", [0], np.int64),
            ("end", [1], np.int64),
            ("axis", [3], np.int64),
            ("one", [1], np.int64),
            ("three", [3], np.int64),
            ("flat", [-1], np.int64),
            ("zero_f", [0.0], np.float32),
            ("size_f", [32.0], np.float32),
        )
    ]
    if dynamic:
        # A data-dependent size, so ONNX Runtime cannot infer it on its own.
        node = helper.make_node
        nodes = [
            node("Reshape", ["in_face:0", "flat"], ["values"]),
            node("Slice", ["values", "start", "end"], ["first"]),
            node("Mul", ["first", "zero_f"], ["zeroed"]),
            node("Add", ["zeroed", "size_f"], ["side_f"]),
            node("Cast", ["side_f"], ["side"], to=TensorProto.INT64),
            node("Concat", ["one", "side", "side", "three"], ["shape"], axis=0),
            node("Reshape", ["in_face:0", "shape"], ["celeb:0"]),
        ]
    else:
        nodes = [helper.make_node("Identity", ["in_face:0"], ["celeb:0"])]
    nodes += [
        helper.make_node("Slice", ["celeb:0", "start", "end", "axis"], ["mask:0"]),
        helper.make_node("Identity", ["mask:0"], ["celeb_mask:0"]),
    ]

    def out(name, channels):
        return helper.make_tensor_value_info(
            name, TensorProto.FLOAT, [1, *size, channels]
        )

    graph = helper.make_graph(
        nodes,
        "dfm",
        [helper.make_tensor_value_info("in_face:0", TensorProto.FLOAT, [1, 32, 32, 3])],
        [out("mask:0", 1), out("celeb:0", 3), out("celeb_mask:0", 1)],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, str(path))
    return str(path)


def _device_cases():
    yield "cpu", ["CPUExecutionProvider"]
    if torch.cuda.is_available():
        yield "cuda", ["CUDAExecutionProvider", "CPUExecutionProvider"]


@pytest.mark.parametrize(("device", "providers"), list(_device_cases()))
def test_symbolic_outputs_match_the_static_model(tmp_path, device, providers):
    img = torch.rand((3, 32, 32), device=device)
    results = []
    for dynamic in (False, True):
        path = _write_model(tmp_path / f"{dynamic}.onnx", dynamic)
        model = DFMModel(path, providers, device)
        shape = model._sess.get_outputs()[0].shape
        assert model._has_dynamic_shape(shape) is dynamic
        results.append(model.convert(img.clone()))

    for fixed, symbolic in zip(*results):
        assert symbolic.device.type == device
        torch.testing.assert_close(fixed, symbolic)
    torch.testing.assert_close(results[1][0], img.permute(1, 2, 0))


@pytest.mark.parametrize(
    ("shape", "dynamic"),
    [
        ([1, 224, 224, 3], False),
        (["batch", 224, 224, 3], False),
        ([1, "224", "224", 1], False),
        ([1, "h", "w", 3], True),
        ([1, None, None, 3], True),
        ([1, 0, 224, 3], True),
        (None, True),
    ],
)
def test_dynamic_shape_detection(shape, dynamic):
    assert DFMModel._has_dynamic_shape(shape) is dynamic
