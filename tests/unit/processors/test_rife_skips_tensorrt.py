"""RIFE returns wrong frames on the TensorRT EP, so it must stay on the CUDA EP."""

from app.processors.frame_enhancers import RIFE_PREVIEW_MODEL_NAMES
from app.processors.models_processor import ONNX_MODELS_SKIP_TENSORRT_EP


def test_every_rife_model_skips_tensorrt():
    assert set(RIFE_PREVIEW_MODEL_NAMES) <= ONNX_MODELS_SKIP_TENSORRT_EP
