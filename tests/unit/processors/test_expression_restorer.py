"""Expression restorer: Advanced mode, Camera Gaze Lock and Normalize Lips."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import app
from app.processors.frame_edits import FrameEdits, _lock_gaze_to_camera
from app.processors.utils import faceutil

EYES, LIDS = [11, 15], [13, 16]
ADVANCED_EYES = {
    "FaceExpressionModeSelection": "Advanced",
    "FaceExpressionEyesToggle": True,
}
LOCK = {
    "FaceExpressionCameraGazeToggle": True,
    "FaceExpressionCameraGazeStrengthDecimalSlider": 1.0,
}


def _info(yaw: float = 0.0, pitch: float = 0.0, seed: int = 0) -> dict:
    gen = torch.Generator().manual_seed(seed)
    return {
        "yaw": torch.tensor([[yaw]]),
        "pitch": torch.tensor([[pitch]]),
        "roll": torch.tensor([[0.0]]),
        "t": torch.tensor([[0.1, -0.2, 0.0]]),
        "scale": torch.tensor([[1.5]]),
        "kp": torch.randn(1, 21, 3, generator=gen) * 0.2,
        "exp": torch.randn(1, 21, 3, generator=gen) * 0.01,
    }


def _lock(info, motion=None, open_ratio=0.4, strength=1.0, offset=0.0):
    rotation = faceutil.get_rotation_matrix(info["pitch"], info["yaw"], info["roll"])
    motion = torch.zeros(1, 21, 3) if motion is None else motion
    return _lock_gaze_to_camera(motion, info, rotation, open_ratio, strength, offset)


def _gaze(info, motion):
    """Expression offset the eyes end up with."""
    return (info["exp"] + motion / info["scale"])[0, EYES, :2]


def test_every_faceutil_function_the_app_uses_exists():
    missing = set()
    root = Path(app.__path__[0])
    for file in root.rglob("*.py"):
        if "external" in file.parts:
            continue
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "faceutil"
                and not hasattr(faceutil, node.attr)
            ):
                missing.add((file.name, node.attr))
    assert missing == set()


def test_full_strength_reaches_the_camera_whatever_the_motion_was():
    info = _info(yaw=20.0, pitch=10.0)
    still = _lock(info)
    moved = _lock(info, torch.randn(1, 21, 3) * 0.05)
    torch.testing.assert_close(_gaze(info, still), _gaze(info, moved))


def test_eyes_turn_against_the_head():
    left, front, right = (
        _gaze(info, _lock(info))[:, 0] for info in map(_info, (-20.0, 0.0, 20.0))
    )
    assert (left < -0.005).all() and (right > 0.005).all()
    assert front.abs().max() < 1e-6


def test_half_strength_turns_part_of_the_way():
    info = _info(yaw=45.0)  # 1.25 * cos(45)^2 * 0.5 = 0.3125 of the way
    start, full = info["exp"][0, EYES, :2], None
    half = _gaze(info, _lock(info, strength=0.5))
    full = _gaze(info, _lock(_info(yaw=45.0), strength=5.0))
    torch.testing.assert_close(half, torch.lerp(start, full, 0.3125))


@pytest.mark.parametrize("case", [{"strength": 0.0}, {"open_ratio": 0.10}])
def test_no_strength_or_closed_eyes_leave_the_motion_alone(case):
    motion = torch.randn(1, 21, 3)
    assert _lock(_info(yaw=20.0), motion, **case) is motion


def test_only_eyes_and_lids_move():
    motion = torch.randn(1, 21, 3)
    before = motion.clone()
    out = _lock(_info(yaw=20.0, pitch=10.0), motion)
    torch.testing.assert_close(motion, before)
    changed = (out != motion)[0]
    assert set(changed.any(dim=1).nonzero().flatten().tolist()) == set(EYES + LIDS)
    assert not changed[:, 2].any() and not changed[LIDS, 0].any()
    eye_shift = (out - motion)[0, EYES, 1]
    torch.testing.assert_close((out - motion)[0, LIDS, 1], eye_shift * 0.35)


# --- The restorer itself, with the networks replaced ---


def _face_landmarks(eye_open: float) -> np.ndarray:
    """203 points of a front view whose eyes are ``eye_open`` high per unit of width."""
    rng = np.random.default_rng(0)
    pts = rng.uniform(180, 330, (203, 2)).astype(np.float32)
    for first, x in ((0, 180.0), (24, 290.0)):
        pts[first], pts[first + 12] = (x, 220.0), (x + 50.0, 220.0)
        half = 50.0 * eye_open / 2
        pts[first + 6], pts[first + 18] = (
            (x + 25.0, 220.0 - half),
            (x + 25.0, 220.0 + half),
        )
    return pts


@pytest.fixture
def restore():
    """Run the restorer and return the keypoints sent to the image generator."""

    def run(eye_open: float = 0.6, **parameters):
        lmk = _face_landmarks(eye_open)
        sent = []

        def motion(img, *_a):
            infos = [_info(20.0, 5.0, seed) for seed in range(2)]
            return {k: torch.cat([i[k] for i in infos]) for k in infos[0]}

        def decode(_features, _source, driving, *_a):
            sent.append(driving.clone())
            return torch.zeros(1, 3, 512, 512)

        models = SimpleNamespace(
            device="cpu",
            lp_lip_array=np.zeros((1, 21, 3), dtype=np.float32),
            run_detect_landmark=lambda *a, **k: (None, lmk, None),
            lp_motion_extractor=motion,
            lp_stitch=lambda *a: torch.zeros(1, 65),
            lp_retarget_eye=lambda *a: torch.full((1, 21, 3), 0.01),
            lp_retarget_lip=lambda _x, ratio, *_a: torch.full(
                (1, 21, 3), 0.02 if ratio[0, -1] == 0 else 0.0
            ),
            lp_appearance_feature_extractor=lambda *a: None,
            lp_warp_decode=decode,
        )
        face = torch.zeros(3, 512, 512, dtype=torch.uint8)
        FrameEdits(models).apply_face_expression_restorer(
            face, face, parameters, driving_kps=lmk, control={}
        )
        return sent[0]

    return run


@pytest.mark.parametrize("region", ["Eyes", "Lips"])
def test_advanced_mode_works_with_wide_open_eyes(restore, region):
    landmarks = _face_landmarks(0.6)
    assert faceutil.calc_eye_close_ratio(landmarks[None])[0][0] > 0.40
    restore(
        **{
            "FaceExpressionModeSelection": "Advanced",
            f"FaceExpression{region}Toggle": True,
            "FaceExpressionRetargetingEyesBothEnableToggle": True,
        }
    )


def test_normalized_eye_ratio_follows_the_most_closed_eye():
    landmarks = _face_landmarks(0.5)
    source = faceutil.calc_eye_close_ratio(landmarks[None])[0]
    for driver, expected in (([0.45, 0.3], 0.3), ([0.02, 0.4], 0.08)):
        ratio = faceutil.calc_combined_eye_ratio_norm([driver], landmarks, "cpu")
        assert ratio.shape == (1, 3)
        assert ratio[0].tolist() == pytest.approx([*source, expected])


def test_other_eye_settings_do_not_change_the_locked_gaze(restore):
    locked = restore(**ADVANCED_EYES, **LOCK)[0, EYES, :2]
    unlocked = restore(**ADVANCED_EYES)[0, EYES, :2]
    assert (locked - unlocked).abs().max() > 1e-3
    for extra in (
        {"FaceExpressionFriendlyFactorEyesDecimalSlider": 0.0},
        {"FaceExpressionFriendlyFactorEyesDecimalSlider": 2.0},
        {"FaceExpressionRetargetingEyesBothEnableToggle": True},
        {"FaceExpressionRelativeEyesToggle": True},
    ):
        other = restore(**ADVANCED_EYES, **LOCK, **extra)[0, EYES, :2]
        torch.testing.assert_close(other, locked)


@pytest.mark.parametrize(
    "parameters",
    [
        # Auto Mouth switches a copy of the face settings to Simple.
        {"FaceExpressionModeSelection": "Simple"},
        {"FaceExpressionModeSelection": "Advanced", "FaceExpressionLipsToggle": True},
    ],
)
def test_lock_needs_advanced_mode_with_the_eyes_on(restore, parameters):
    assert torch.equal(restore(**parameters, **LOCK), restore(**parameters))


# --- Normalize Lips in Advanced mode ---

LIPS = [3, 6, 12, 14, 17, 19, 20]
ADVANCED_LIPS = {
    "FaceExpressionModeSelection": "Advanced",
    "FaceExpressionLipsToggle": True,
    "FaceExpressionNeutral_LipsDecimalSlider": 1.0,
}
RELATIVE = {"FaceExpressionRelativeLipsToggle": True}
RETARGET = {"FaceExpressionRetargetingLipsBothEnableToggle": True}
NORMALIZE = {"FaceExpressionNormalizeLipsBothEnableToggle": True}


def _lip_change(restore, **parameters):
    """What Normalize Lips adds to the lip keypoints."""
    before = restore(**ADVANCED_LIPS, **parameters)
    after = restore(**ADVANCED_LIPS, **parameters, **NORMALIZE)
    return (after - before)[0, LIPS]


def test_normalize_lips_closes_an_open_mouth_before_relative_motion(restore):
    # The fake network answers 0.02 when asked to close the mouth.
    change = _lip_change(restore, **RELATIVE)
    torch.testing.assert_close(change, torch.full_like(change, 0.02))
    # With retargeting, half of the vertical motion comes from the relative branch.
    change = _lip_change(restore, **RELATIVE, **RETARGET)
    torch.testing.assert_close(change[:, 1], torch.full((len(LIPS),), 0.01))


@pytest.mark.parametrize(
    "parameters",
    [
        # Absolute motion already replaces the mouth: closing it would shut it.
        {},
        RETARGET,
        {**RELATIVE, "FaceExpressionNormalizeLipsThresholdBothDecimalSlider": 9.0},
    ],
)
def test_normalize_lips_leaves_the_rest_alone(restore, parameters):
    assert not _lip_change(restore, **parameters).any()
