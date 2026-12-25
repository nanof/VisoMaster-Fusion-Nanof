"""The batch-1 LivePortrait motion ONNX gets a copy that accepts any batch."""

import os

import numpy as np
import onnx
import onnxruntime
from onnx import TensorProto, helper

from app.processors.models_data import dynamic_batch_onnx_models
from app.processors.models_processor import ModelsProcessor

MODEL = "LivePortraitMotionExtractor"


def _write_batch_one_model(path):
    graph = helper.make_graph(
        [
            helper.make_node("Relu", ["img"], ["mid"]),
            helper.make_node("Neg", ["mid"], ["out"]),
        ],
        "g",
        [helper.make_tensor_value_info("img", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])],
        value_info=[helper.make_tensor_value_info("mid", TensorProto.FLOAT, [1, 4])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, path)


def _ensure(name, path):
    return ModelsProcessor._ensure_dynamic_batch_onnx(None, name, path)


def test_motion_extractor_is_listed():
    assert MODEL in dynamic_batch_onnx_models


def test_sidecar_accepts_two_faces_and_is_reused(tmp_path):
    path = str(tmp_path / "m.onnx")
    _write_batch_one_model(path)
    sidecar = _ensure(MODEL, path)
    assert sidecar == str(tmp_path / "m.batch.onnx")
    session = onnxruntime.InferenceSession(sidecar, providers=["CPUExecutionProvider"])
    out = session.run(None, {"img": np.ones((2, 4), np.float32)})[0]
    assert out.shape == (2, 4)

    written = os.path.getmtime(sidecar)
    assert _ensure(MODEL, path) == sidecar
    assert os.path.getmtime(sidecar) == written
    assert sorted(os.listdir(tmp_path)) == ["m.batch.onnx", "m.onnx"]


def test_other_models_and_broken_files_keep_the_original(tmp_path):
    path = str(tmp_path / "m.onnx")
    _write_batch_one_model(path)
    assert _ensure("Inswapper128", path) == path
    broken = tmp_path / "broken.onnx"
    broken.write_bytes(b"not a model")
    assert _ensure(MODEL, str(broken)) == str(broken)
