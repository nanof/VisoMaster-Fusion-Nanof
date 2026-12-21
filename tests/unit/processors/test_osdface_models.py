from pathlib import Path
from unittest.mock import MagicMock
import hashlib
import inspect
import zipfile

import torch

from app.helpers import multipart_zip_downloader
from app.processors.face_restorers import FaceRestorers
from app.processors.models_data import (
    compound_models_mapping,
    fp16_safe_models_list,
    models_list,
)
from app.ui.widgets.models_toggle_data import MODELS_TOGGLE_MAP


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def test_osdface_assets_are_registered():
    entries = {item["model_name"]: item for item in models_list}

    expected = {
        "OSDFacePromptEncoder": (
            "osdface/prompt_encoder.onnx",
            "83187cb142963151ff8abb7454e119e0a7e248e17c03c8deaa9a14bd6ba8f2a9",
            "prompt_encoder.onnx",
        ),
        "OSDFaceVAEEncoder": (
            "osdface/vae_encoder.onnx",
            "95f6d278737a864b02f99e51ac8cd00bdfb6c0b515b6d157470689fe0257dfa7",
            "vae_encoder.onnx",
        ),
        "OSDFaceUNet": (
            "osdface/unet.onnx",
            "b14bdaa36274da7f80f1a628aecbf7a9029239dad6223918432a16430e15c9e4",
            "unet.onnx",
        ),
        "OSDFaceUNetData": (
            "osdface/unet.onnx.data",
            "89a8ed18e13a5254874d567f6fc3607363af0103b249679951f167b6580bcc2c",
            "unet.onnx.data",
        ),
        "OSDFaceVAEDecoder": (
            "osdface/vae_decoder.onnx",
            "d3ac89733f86e445b3d106e801860455cb5f44f289c12cc4673c0dfccff4e051",
            "vae_decoder.onnx",
        ),
        "OSDFaceScheduler": (
            "osdface/scheduler.json",
            "fa7586cae137df656b274b2fdbfb551e95bc9fe42334354007c2ba13db6fd0c7",
            "scheduler.json",
        ),
    }

    for model_name, (local_suffix, sha256, asset_name) in expected.items():
        assert (
            entries[model_name]["local_path"].replace("\\", "/").endswith(local_suffix)
        )
        assert entries[model_name]["hash"] == sha256
        if model_name == "OSDFaceUNetData":
            assert "url" not in entries[model_name]
        else:
            assert entries[model_name]["url"] == (
                f"https://github.com/Glat0s/OSDFace-onnx/releases/download/v0.0.1/{asset_name}"
            )


def test_osdface_unet_external_data_sidecar_is_registered():
    entries = {item["model_name"]: item for item in models_list}

    assert "external_data" not in entries["OSDFaceUNet"]
    assert (
        entries["OSDFaceUNetData"]["local_path"]
        .replace("\\", "/")
        .endswith("osdface/unet.onnx.data")
    )
    assert entries["OSDFaceUNetData"]["hash"] == (
        "89a8ed18e13a5254874d567f6fc3607363af0103b249679951f167b6580bcc2c"
    )
    multipart_zip = entries["OSDFaceUNetData"]["multipart_zip"]
    assert multipart_zip["member"] == "unet.onnx.data"
    assert multipart_zip["hash"] == (
        "ced4b8a667a54f92b1ac149f8f5006c7b7eb4770d8301f82aaea34ec281b51cf"
    )
    assert [part["model_name"] for part in multipart_zip["parts"]] == [
        "OSDFaceUNetDataZip001",
        "OSDFaceUNetDataZip002",
    ]
    assert [part["hash"] for part in multipart_zip["parts"]] == [
        "e23d1a35c93ede05d00a78359381b5804368b7951596244a502dd92856e9eea3",
        "7a404682246d84ed3d5f0e3ab8b24f062bc3d723c79e701bcec440473fb4b9d1",
    ]


def test_osdface_is_exposed_as_face_restorer():
    layout_source = Path("app/ui/widgets/common_layout_data.py").read_text(
        encoding="utf-8"
    )

    assert '"requiredSelectionValue": "OSDFace"' in layout_source
    assert '"OSDFaceTimestepSlider"' in layout_source
    assert '"OSDFaceLatentStrengthDecimalSlider"' in layout_source
    assert '"OSDFaceTimestep2Slider"' in layout_source
    assert '"OSDFaceLatentStrength2DecimalSlider"' in layout_source
    assert "399 is the paper default" in layout_source
    assert "OSDFace's fidelity control" in layout_source
    assert "OSDFace is never replaced" in layout_source
    assert "OSDFace always runs every frame" in layout_source
    assert "OSDFacePromptEncoder" in MODELS_TOGGLE_MAP
    assert "OSDFacePromptEncoder" not in fp16_safe_models_list
    assert "OSDFaceVAEEncoder" in fp16_safe_models_list
    assert "OSDFaceUNet" not in fp16_safe_models_list
    assert "OSDFaceVAEDecoder" in fp16_safe_models_list
    assert FaceRestorers.osdface_model_names == (
        "OSDFacePromptEncoder",
        "OSDFaceVAEEncoder",
        "OSDFaceUNet",
        "OSDFaceVAEDecoder",
    )
    assert compound_models_mapping["OSDFace"] == FaceRestorers.osdface_model_names
    restorers_source = Path("app/processors/face_restorers.py").read_text(
        encoding="utf-8"
    )
    assert "_gfpgan_prefers_torch" in restorers_source
    assert "def run_OSDFace" in restorers_source
    assert "def _run_osdface_ort" in restorers_source
    assert "def _osdface_scratch_tensor" in restorers_source

    run_src = inspect.getsource(FaceRestorers.run_OSDFace)
    assert "copy_outputs_to_cpu" not in run_src
    assert "_run_model_with_lazy_build_check" not in run_src
    assert "_run_osdface_ort" in run_src
    assert "_osdface_scratch_tensor" in run_src
    assert (
        "copy_outputs_to_cpu()"
        not in inspect.getsource(FaceRestorers._run_osdface_ort)
    )


def test_osdface_scratch_tensors_are_reused_until_unload():
    restorers = FaceRestorers(MagicMock())
    first = restorers._osdface_scratch_tensor(
        "decoded", (1, 3, 8, 8), torch.float32, torch.device("cpu")
    )
    second = restorers._osdface_scratch_tensor(
        "decoded", (1, 3, 8, 8), torch.float32, torch.device("cpu")
    )
    assert first is second
    restorers.unload_models()
    assert restorers._osdface_scratch == {}


def test_multipart_zip_helper_reconstructs_and_extracts_model(tmp_path, monkeypatch):
    source_model = tmp_path / "unet.onnx.data"
    source_model.write_bytes(b"osdface model sidecar")

    archive_path = tmp_path / "unet.onnx.data.zip"
    with zipfile.ZipFile(archive_path, "w", allowZip64=True) as zf:
        zf.write(source_model, arcname="unet.onnx.data")

    archive_bytes = archive_path.read_bytes()
    part_1 = tmp_path / "unet.onnx.data.zip.001"
    part_2 = tmp_path / "unet.onnx.data.zip.002"
    midpoint = len(archive_bytes) // 2
    part_1.write_bytes(archive_bytes[:midpoint])
    part_2.write_bytes(archive_bytes[midpoint:])
    source_model.unlink()

    def fake_download_file(*args, **kwargs):
        return True

    monkeypatch.setattr(multipart_zip_downloader, "download_file", fake_download_file)

    model_data = {
        "model_name": "OSDFaceUNetData",
        "local_path": str(source_model),
        "hash": hashlib.sha256(b"osdface model sidecar").hexdigest(),
        "multipart_zip": {
            "member": "unet.onnx.data",
            "hash": _sha256(archive_path),
            "parts": [
                {
                    "model_name": "OSDFaceUNetDataZip001",
                    "local_path": str(part_1),
                    "hash": _sha256(part_1),
                    "url": "https://example.invalid/001",
                },
                {
                    "model_name": "OSDFaceUNetDataZip002",
                    "local_path": str(part_2),
                    "hash": _sha256(part_2),
                    "url": "https://example.invalid/002",
                },
            ],
        },
    }

    assert multipart_zip_downloader.download_multipart_zip_model(model_data)
    assert source_model.read_bytes() == b"osdface model sidecar"


# --- Restorer un-warp: border padding + feathered validity mask (upstream #403) ---

_ARCFACE_DST = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
]
_FFHQ_KPS = [
    [192.98138, 239.94708],
    [318.90277, 240.1936],
    [256.63416, 314.01935],
    [201.26117, 371.41043],
    [313.08905, 371.15118],
]


def _cpu_restorers():
    import numpy as np

    mp = MagicMock()
    mp.device = "cpu"
    mp.get_effective_torch_device.return_value = torch.device("cpu")
    mp.FFHQ_kps = np.array(_FFHQ_KPS)
    mp.arcface_dst = np.array(_ARCFACE_DST, dtype=np.float32)
    fr = FaceRestorers(mp)
    fr._set_active_model = lambda *_a, **_kw: None  # type: ignore[method-assign]
    return fr


def _ffhq_inverse(dst):
    import numpy as np
    from skimage import transform as trans

    tform = trans.SimilarityTransform()
    tform.estimate(np.asarray(dst, dtype=np.float64), np.array(_FFHQ_KPS))
    return torch.from_numpy(tform.inverse.params[0:2]).float().unsqueeze(0)


def test_apply_facerestorer_ffhq_warps_avoid_black_borders():
    """Forward and inverse FFHQ warps must not feed or emit black strips."""
    import numpy as np

    from app.processors.utils import faceutil

    fr = _cpu_restorers()
    seen_inputs: list[torch.Tensor] = []

    def _passthrough_osdface(inp, out, **_kw):
        seen_inputs.append(inp.clone())
        out.copy_(inp)
        return True

    fr.run_OSDFace = _passthrough_osdface  # type: ignore[method-assign]

    uniform_face = torch.full((3, 512, 512), 160, dtype=torch.uint8)
    for mode in ("inswapper128", "arcface128"):
        seen_inputs.clear()
        tpl = np.squeeze(faceutil.get_arcface_template(image_size=512, mode=mode))
        out = fr.apply_facerestorer(
            uniform_face, "Blend", "OSDFace", 100.0, 0.5, 50.0, blend_dst=tpl
        )
        assert len(seen_inputs) == 1
        # Uniform 160 in [-1, 1] is ~+0.255; zero-padded black strips would be -1.0
        assert float(seen_inputs[0].min().item()) > 0.15, mode
        assert float(out.min().item()) >= 150.0, mode


def test_apply_facerestorer_valid_mask_is_feathered_without_hard_seam():
    """Where the FFHQ box ends inside the crop, the seam back to the swap is smooth."""
    from app.processors.utils import faceutil

    fr = _cpu_restorers()

    def _bright_osdface(_inp, out, **_kw):
        out.fill_(0.6)  # ~204 in [0, 255]
        return True

    fr.run_OSDFace = _bright_osdface  # type: ignore[method-assign]

    orig = torch.full((3, 512, 512), 100, dtype=torch.uint8)
    af_frontal = faceutil.src3.copy() * 4.0
    af_frontal[:, 0] += 32.0
    out = fr.apply_facerestorer(
        orig, "Blend", "OSDFace", 100.0, 0.5, 50.0, blend_dst=af_frontal
    )
    # Bottom edge, outside the FFHQ box, keeps the original swap
    assert abs(float(out[0, 510, 256].item()) - 100.0) < 1.0
    # Centre gets the full restored value
    assert abs(float(out[0, 256, 256].item()) - 204.0) < 2.0
    col = out[0, 460:512, 256].float()
    assert float(torch.abs(col[1:] - col[:-1]).max().item()) < 30.0


def test_feathered_warp_valid_mask_ramps_and_zeroes_outside():
    from app.processors.utils import faceutil

    vm = faceutil.build_feathered_warp_valid_mask(
        512,
        512,
        _ffhq_inverse(faceutil.get_arcface_template(512, "inswapper128")[0]),
        (512, 512),
    )
    assert vm.shape == (1, 512, 512)
    assert float(vm[0, 256, 256].item()) == 1.0
    col = vm[0, :, 256]
    assert float(torch.abs(col[1:] - col[:-1]).max().item()) < 0.35

    af_frontal = faceutil.src3.copy() * 4.0
    af_frontal[:, 0] += 32.0
    vm_af = faceutil.build_feathered_warp_valid_mask(
        512, 512, _ffhq_inverse(af_frontal), (512, 512)
    )
    assert float(vm_af[0, 511, 256].item()) == 0.0
    col_af = vm_af[0, :, 256]
    assert float(torch.abs(col_af[1:] - col_af[:-1]).max().item()) < 0.35
