"""Swap crop template, degenerate landmarks and face-mask morphology/ovals."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from skimage import transform as trans

from app.processors.face_masks import FaceMasks
from app.processors.face_swappers import FaceSwappers
from app.processors.utils import faceutil
from app.processors.workers.frame_worker import FrameWorker

FFHQ = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.1936],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ]
)


def _worker() -> FrameWorker:
    worker = FrameWorker.__new__(FrameWorker)
    worker.models_processor = SimpleNamespace(FFHQ_kps=FFHQ)
    return worker


def _masks() -> FaceMasks:
    mp = SimpleNamespace(
        device="cpu", get_effective_torch_device=lambda: torch.device("cpu")
    )
    return FaceMasks(mp)


# --- templates ---------------------------------------------------------------


def test_arcface128_shifts_only_x_of_every_point():
    before = faceutil.arcface_src.copy()
    template = faceutil.get_arcface_template(128, "arcface128")
    np.testing.assert_allclose(template[..., 0], before[..., 0] + 8.0, atol=1e-4)
    np.testing.assert_allclose(template[..., 1], before[..., 1], atol=1e-4)
    np.testing.assert_array_equal(faceutil.arcface_src, before)


def test_inswapper_template_is_centred_and_undistorted():
    crop = faceutil.get_arcface_template(512, "inswapper128")[0]
    canonical = faceutil.get_arcface_template(512, "arcface128")[0]
    np.testing.assert_allclose(crop.mean(axis=0), [256.0, 294.0], atol=0.01)
    tform = faceutil.estimate_face_similarity(canonical, crop)
    assert tform.scale == pytest.approx(0.8877, abs=1e-3)
    np.testing.assert_allclose(tform(canonical), crop, atol=0.01)


@pytest.mark.parametrize(
    ("model", "mode"),
    [
        ("Inswapper128", "inswapper128"),
        ("InStyleSwapper256 Version A", "inswapper128"),
        ("DeepFaceLive (DFM)", "inswapper128"),
        ("SimSwap512", "arcface128"),
        ("HyperSwap-v3", "arcface128"),
    ],
)
def test_swapper_tform_maps_landmarks_onto_its_template(model, mode):
    template = faceutil.get_arcface_template(512, mode)[0]
    kps = template * 0.5 + np.array([100.0, 40.0])
    tform = _worker().get_face_similarity_tform(model, kps)
    np.testing.assert_allclose(tform(kps), template, atol=0.05)
    np.testing.assert_allclose(tform._swapper_template_dst, template, atol=1e-3)


def test_pose_aware_tform_remembers_the_selected_template():
    templates = faceutil.get_arcface_template(512, "arcfacemap")
    tform = _worker().get_face_similarity_tform("GhostFace-v2", templates[3])
    np.testing.assert_allclose(tform._swapper_template_dst, templates[3], atol=1e-3)


def test_blend_template_follows_face_scale_except_for_alphaface():
    worker = _worker()
    kps = faceutil.get_arcface_template(512, "arcface128")[0]
    params = {"FaceAdjEnableToggle": True, "FaceScaleAmountSlider": 10}
    tform = worker.get_face_similarity_tform("Inswapper128", kps)
    dst = tform._swapper_template_dst
    np.testing.assert_allclose(
        worker._restorer_blend_template(tform, "Inswapper128", params),
        (dst - 256.0) * 1.1 + 256.0,
        atol=1e-3,
    )
    for model, p in (("AlphaFace", params), ("Inswapper128", {})):
        np.testing.assert_array_equal(
            worker._restorer_blend_template(tform, model, p), dst
        )


def _reference_similarity(src, dst):
    if hasattr(trans.SimilarityTransform, "from_estimate"):
        return trans.SimilarityTransform.from_estimate(src, dst)
    tform = trans.SimilarityTransform()
    assert tform.estimate(src, dst)
    return tform


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_similarity_matches_scikit_image(dtype):
    rng = np.random.default_rng(3)
    for index in range(300):
        template = faceutil.arcface_src[0] * rng.uniform(1.0, 9.0)
        angle, scale = rng.uniform(-np.pi, np.pi), rng.uniform(0.2, 9.0)
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        kps = faceutil.arcface_src[0] @ rotation * scale + rng.uniform(0, 3000, 2)
        kps = kps + rng.normal(0, 4.0 * scale, (5, 2))
        if index % 3 == 0:  # mirrored points must still give a rotation, not a flip
            kps[:, 0] = 3000.0 - kps[:, 0]
        kps = kps.astype(dtype)
        tform = faceutil.estimate_face_similarity(kps, template)
        expected = _reference_similarity(
            kps.astype(np.float64), template.astype(np.float64)
        )
        np.testing.assert_allclose(tform(kps), expected(kps), atol=1e-6)
        assert tform.scale == pytest.approx(expected.scale)
        assert tform.rotation == pytest.approx(expected.rotation)


def test_similarity_rejects_points_that_only_differ_by_rounding():
    kps = np.full((5, 2), 1000.1)
    kps[2, 0] = np.nextafter(kps[2, 0], np.inf)
    assert faceutil.estimate_face_similarity(kps, faceutil.arcface_src[0]) is None
    huge = faceutil.arcface_src[0].astype(np.float64) * 1e200
    assert faceutil.estimate_face_similarity(huge, faceutil.arcface_src[0]) is None


# --- degenerate landmarks ----------------------------------------------------

BAD_LANDMARKS = [
    np.full((5, 2), 10.0),
    np.full((5, 2), np.nan),
    np.zeros((4, 2)),
]


@pytest.mark.parametrize("kps", BAD_LANDMARKS)
def test_degenerate_landmarks_raise_a_value_error(kps):
    with pytest.raises(faceutil.FaceAlignmentError):
        faceutil.estimate_norm(kps, 112)
    for model in ("Inswapper128", "CSCS", "ReHiFace-S", "GhostFace-v1"):
        with pytest.raises(ValueError):
            _worker().get_face_similarity_tform(model, kps)
    assert faceutil.get_face_orientation(100.0, kps) is None


@pytest.mark.parametrize("kps", BAD_LANDMARKS)
def test_recognition_skips_only_the_invalid_face(kps):
    import threading

    swappers = FaceSwappers.__new__(FaceSwappers)
    swappers.current_arcface_model = None
    swappers.models_processor = SimpleNamespace(
        model_lock=threading.RLock(), get_onnx_session=lambda _n: object()
    )
    image = torch.zeros((3, 64, 64), dtype=torch.uint8)
    assert swappers.run_recognize_direct(image, kps) == (None, None)


# --- masks -------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["conv", "pool", "iter_pool"])
def test_negative_radius_erodes_and_positive_dilates(mode):
    mask = torch.zeros((41, 41))
    mask[10:31, 10:31] = 1.0
    fm = _masks()
    eroded = fm._dilate_binary(mask, -3, mode)
    dilated = fm._dilate_binary(mask, 3, mode)
    assert eroded.sum() == 15 * 15
    assert dilated.sum() > mask.sum()
    assert torch.all(eroded <= mask) and torch.all(mask <= dilated)


def test_mouth_oval_stays_on_the_mouth_when_clipped_by_the_crop_edge():
    size = 200
    orig = torch.ones((3, size, size)) * 200.0
    # Mouth next to the left edge: the region is clipped there.
    kps = np.array([[60, 60], [90, 60], [75, 80], [5, 150], [35, 150]])
    out = _masks().restore_mouth(
        orig,
        torch.zeros_like(orig),
        kps,
        blend_alpha=0.0,
        feather_radius=1,
        size_factor=1.0,
        radius_factor_x=1.0,
        radius_factor_y=1.0,
    )
    restored = out[0] > 100
    ys, xs = torch.where(restored)
    assert restored[150, 20]
    assert float(ys.float().mean()) == pytest.approx(150, abs=1.5)
    assert int(xs.max()) <= 20 + 30


def _run_xseg(mouth, blur2):
    fm = _masks()
    fm.models_processor.get_onnx_session = lambda _n: object()
    fm.models_processor.get_ort_io_torch_dtype = lambda *_a, **_k: torch.float32

    def fake_xseg(_img, out):
        out.zero_()
        out[..., 60:200, 60:200] = 1.0

    fm.run_dfl_xseg = fake_xseg
    params = {"DFLXSeg2SizeSlider": 20, "XSeg2BlurSlider": blur2}
    img = torch.zeros((3, 256, 256))
    return fm.apply_dfl_xseg(img, 0, mouth, params)[0]


def test_xseg_mouth_seam_is_hard_without_blur_and_feathered_with_it():
    mouth = torch.zeros((1, 256, 256))
    mouth[:, 180:230, 100:160] = 1.0
    plain = _run_xseg(0, 0)  # no mouth mask: the caller passes a plain 0
    assert plain.shape == (1, 256, 256)

    hard = _run_xseg(mouth, 0)
    outside = mouth == 0
    assert torch.equal(hard[outside], plain[outside])
    assert set(hard.unique().tolist()) <= {0.0, 1.0}
    assert not torch.equal(hard, plain)

    soft = _run_xseg(mouth, 5)
    assert ((soft > 0.05) & (soft < 0.95)).any()
    # From inside the face, across the mouth edge and out (XSeg's own top edge
    # at row 60 stays hard: its blur is off).
    assert float(soft[0, 100:, 130].diff().abs().max()) < 0.6
    assert float(hard[0, 100:, 130].diff().abs().max()) == 1.0
    assert torch.equal(_run_xseg(0, 5), plain)
