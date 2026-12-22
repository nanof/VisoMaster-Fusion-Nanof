"""Motion-compensated face anti-flicker: gating, resets and the display hook."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np

from app.helpers.temporal_antiflicker import FaceAntiFlicker

H, W = 240, 320
BOX = (0.25, 0.25, 0.75, 0.75)  # 80..240 x 60..180 pixels


def _scene(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(1234)
    tex = rng.integers(40, 220, (H, W, 3), dtype=np.uint8)
    tex = cv2.GaussianBlur(tex, (0, 0), 2)
    noise = np.random.default_rng(seed).normal(0, 6, tex.shape)
    return np.clip(tex.astype(np.float64) + noise, 0, 255).astype(np.uint8)


def _apply(af, frame, fn, boxes, strength=100):
    """apply() writes into its input: keep the caller's array intact."""
    return af.apply(frame.copy(), fn, boxes, strength)


def test_strength_zero_or_no_boxes_is_a_no_op():
    af = FaceAntiFlicker()
    a, b = _scene(1), _scene(2)
    _apply(af, a, 1, [BOX], 50)
    assert np.array_equal(_apply(af, b, 2, [BOX], 0), b)
    assert np.array_equal(_apply(af, b, 3, None, 50), b)


def test_shimmer_inside_the_face_is_reduced_and_the_rest_untouched():
    af = FaceAntiFlicker()
    a, b = _scene(1), _scene(2)
    assert np.array_equal(_apply(af, a, 1, [BOX]), a)  # first frame only primes
    out = _apply(af, b, 2, [BOX])

    face = (slice(70, 170), slice(90, 230))
    flicker_before = np.abs(b[face].astype(int) - a[face].astype(int)).mean()
    flicker_after = np.abs(out[face].astype(int) - a[face].astype(int)).mean()
    assert flicker_after < 0.75 * flicker_before
    # Outside the expanded region the frame is unchanged.
    assert np.array_equal(out[:20], b[:20])
    assert np.array_equal(out[:, :40], b[:, :40])


def test_real_changes_are_not_smeared():
    af = FaceAntiFlicker()
    a = _scene(1)
    b = _scene(2)
    b[110:130, 130:190] = 10  # a mouth that opens between frames
    _apply(af, a, 1, [BOX])
    out = _apply(af, b, 2, [BOX])
    mouth = (slice(114, 126), slice(136, 184))
    assert np.abs(out[mouth].astype(int) - 10).mean() < 12


def test_state_restarts_on_gaps_and_scene_cuts():
    a, b = _scene(1), _scene(2)
    for second_fn, frame in ((5, b), (2, b // 4)):  # not consecutive; scene cut
        af = FaceAntiFlicker()
        _apply(af, a, 1, [BOX])
        assert np.array_equal(_apply(af, frame, second_fn, [BOX]), frame)


def test_a_face_that_appears_is_not_blended_with_what_was_there():
    af = FaceAntiFlicker()
    a, b = _scene(1), _scene(2)
    new_face = (0.0, 0.0, 0.2, 0.2)  # 0..64 x 0..48 pixels
    b[0:48, 0:64] = 230  # new content where the previous frame had texture
    _apply(af, a, 1, [BOX])
    out = _apply(af, b, 2, [BOX, new_face])
    assert np.abs(out[5:40, 5:55].astype(int) - 230).mean() < 6


def test_drawing_on_a_returned_frame_does_not_change_the_state():
    a, b, c = _scene(1), _scene(2), _scene(3)
    af = FaceAntiFlicker()
    _apply(af, a, 1, [BOX])
    _apply(af, b, 2, [BOX])
    reference = _apply(af, c, 3, [BOX])

    af2 = FaceAntiFlicker()
    _apply(af2, a, 1, [BOX])
    out2 = _apply(af2, b, 2, [BOX])
    out2[:] = 0  # a caller drawing on the frame it got back
    assert np.array_equal(_apply(af2, c, 3, [BOX]), reference)


def _vp(enabled: bool):
    from app.processors.video_processor import VideoProcessor

    vp = SimpleNamespace(
        main_window=SimpleNamespace(
            control={
                "FaceAntiFlickerEnableToggle": enabled,
                "FaceAntiFlickerStrengthSlider": 100,
            }
        ),
        file_type="video",
        frame_face_boxes={},
        _face_antiflicker=FaceAntiFlicker(),
    )
    return vp, VideoProcessor._apply_face_antiflicker


def test_display_hook_consumes_boxes_and_prunes_stale_ones():
    vp, hook = _vp(True)
    a, b = _scene(1), _scene(2)
    vp.frame_face_boxes.update({k: [BOX] for k in range(100)})
    hook(vp, a.copy(), 1)
    out = hook(vp, b.copy(), 2)
    assert not np.array_equal(out, b)
    assert 1 not in vp.frame_face_boxes and 2 not in vp.frame_face_boxes
    assert min(vp.frame_face_boxes) > 2  # frames before the display point dropped


def test_display_hook_off_leaves_frames_alone():
    vp, hook = _vp(False)
    a, b = _scene(1), _scene(2)
    vp.frame_face_boxes.update({1: [BOX], 2: [BOX]})
    hook(vp, a.copy(), 1)
    assert np.array_equal(hook(vp, b.copy(), 2), b)
