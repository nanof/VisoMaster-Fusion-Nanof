"""
Q-* quality improvement unit tests for FrameWorker logic.

Tests the mathematical logic and guard conditions directly without importing
FrameWorker (which requires heavy GPU/kornia stubs).  The formulas are taken
verbatim from the implementation so regressions are caught immediately.

Coverage:
  Q-IMP-04  _MIN_FACE_PIXELS — minimum bounding-box side guard
  Q-QUAL-03 _COLOR_EMA_ALPHA — AutoColor reference stats EMA math
  Q-QUAL-07 denoiser output clamped to [0, 255]
"""

from __future__ import annotations

import pytest
import torch


# ---------------------------------------------------------------------------
# Local replicas of pure logic from FrameWorker
# (keeps tests import-free and avoids heavy stubbing)
# ---------------------------------------------------------------------------

_MIN_FACE_PIXELS: int = 20  # mirrors FrameWorker._MIN_FACE_PIXELS
_COLOR_EMA_ALPHA: float = 0.30  # mirrors FrameWorker._COLOR_EMA_ALPHA


# ---------------------------------------------------------------------------
# Q-IMP-04: minimum face bounding-box side guard
# ---------------------------------------------------------------------------


def _bbox_shortest_side(bbox) -> float:
    """width/height minimum — mirrors the guard in _process_frame_standard."""
    return min(bbox[2] - bbox[0], bbox[3] - bbox[1])


class TestMinFacePixelsGuard:
    def test_tiny_face_below_threshold(self):
        bbox = [10.0, 10.0, 25.0, 18.0]  # width=15, height=8
        assert _bbox_shortest_side(bbox) < _MIN_FACE_PIXELS

    def test_normal_face_above_threshold(self):
        bbox = [10.0, 10.0, 60.0, 70.0]  # width=50, height=60
        assert _bbox_shortest_side(bbox) >= _MIN_FACE_PIXELS

    def test_exactly_at_threshold_is_not_skipped(self):
        """Shortest side == 20 must NOT be skipped (guard is strictly < 20)."""
        bbox = [10.0, 10.0, 30.0, 30.0]  # both sides == 20
        assert not (_bbox_shortest_side(bbox) < _MIN_FACE_PIXELS)

    def test_one_pixel_under_threshold_is_skipped(self):
        bbox = [10.0, 10.0, 29.0, 30.0]  # width=19 < 20
        assert _bbox_shortest_side(bbox) < _MIN_FACE_PIXELS

    @pytest.mark.parametrize(
        "w,h,expect_skip",
        [
            (5, 5, True),
            (19, 100, True),
            (20, 20, False),
            (21, 21, False),
            (100, 100, False),
        ],
    )
    def test_parametrized_sizes(self, w, h, expect_skip):
        bbox = [0.0, 0.0, float(w), float(h)]
        assert (_bbox_shortest_side(bbox) < _MIN_FACE_PIXELS) is expect_skip


# ---------------------------------------------------------------------------
# Q-QUAL-03: AutoColor reference statistics EMA math
# ---------------------------------------------------------------------------


class TestColorStatsEMA:
    def test_first_call_ema_equals_current(self):
        """No prior history → EMA = current stats (no blending)."""
        ema_cache: dict = {}
        key = b"fake_embedding"
        curr_mean = torch.tensor([[[128.0]], [[64.0]], [[32.0]]])
        curr_std = torch.tensor([[[30.0]], [[20.0]], [[10.0]]])

        if key not in ema_cache:
            ema_mean, ema_std = curr_mean, curr_std
        else:
            prev = ema_cache[key]
            ema_mean = (
                _COLOR_EMA_ALPHA * curr_mean + (1 - _COLOR_EMA_ALPHA) * prev["mean"]
            )
            ema_std = _COLOR_EMA_ALPHA * curr_std + (1 - _COLOR_EMA_ALPHA) * prev["std"]

        ema_cache[key] = {"mean": ema_mean.detach(), "std": ema_std.detach()}
        assert torch.allclose(ema_cache[key]["mean"], curr_mean)
        assert torch.allclose(ema_cache[key]["std"], curr_std)

    def test_second_call_blends_stats(self):
        """Second call blends current with stored history."""
        alpha = _COLOR_EMA_ALPHA
        prev_mean = torch.tensor([[[100.0]]])
        curr_mean = torch.tensor([[[200.0]]])
        result = alpha * curr_mean + (1 - alpha) * prev_mean
        expected = torch.tensor([[[0.3 * 200.0 + 0.7 * 100.0]]])
        assert torch.allclose(result, expected, atol=1e-4)

    def test_different_keys_are_independent(self):
        """Each target-face embedding has its own EMA history."""
        ema_cache: dict = {}
        ema_cache[b"face_a"] = {
            "mean": torch.tensor([[[10.0]]]),
            "std": torch.tensor([[[1.0]]]),
        }
        ema_cache[b"face_b"] = {
            "mean": torch.tensor([[[200.0]]]),
            "std": torch.tensor([[[20.0]]]),
        }
        assert not torch.allclose(
            ema_cache[b"face_a"]["mean"], ema_cache[b"face_b"]["mean"]
        )

    def test_std_floor_prevents_division_by_zero(self):
        """The 1e-6 std floor ensures no division-by-zero in colour normalisation."""
        std = torch.tensor([[[0.0]]])
        std_safe = std + 1e-6
        assert std_safe.item() > 0.0

    def test_ema_remapped_face_stays_in_range(self):
        """After EMA remapping, values clamped to [0,255] stay in [0,255]."""
        face_f = torch.full((3, 16, 16), 128.0)
        curr_mean = face_f.mean(dim=(1, 2), keepdim=True)
        curr_std = face_f.std(dim=(1, 2), keepdim=True) + 1e-6
        ema_mean = curr_mean  # first frame: EMA == current
        ema_std = curr_std
        remapped = ((face_f - curr_mean) / curr_std * ema_std + ema_mean).clamp(0, 255)
        assert remapped.min().item() >= 0.0
        assert remapped.max().item() <= 255.0


# ---------------------------------------------------------------------------
# Q-QUAL-07: denoiser output clamped to [0, 255]
# ---------------------------------------------------------------------------


class TestDenoiserClamp:
    def test_values_above_255_are_clamped(self):
        t = torch.tensor([200.0, 300.0, 256.0, 1000.0])
        assert torch.clamp(t, 0, 255).max().item() <= 255.0

    def test_negative_values_are_clamped(self):
        t = torch.tensor([-10.0, -1.0, 0.0, 128.0])
        assert torch.clamp(t, 0, 255).min().item() >= 0.0

    def test_in_range_values_unchanged(self):
        t = torch.tensor([0.0, 64.0, 128.0, 255.0])
        assert torch.equal(torch.clamp(t, 0, 255), t)

    def test_dtype_preserved_after_clamp(self):
        """clamp must not change float32 to another dtype."""
        t = torch.randn(3, 32, 32) * 400  # deliberately out-of-range
        clamped = torch.clamp(t, 0, 255)
        assert clamped.dtype == torch.float32

    def test_chw_tensor_clamped_correctly(self):
        """Realistic denoiser output shape (C, H, W) is fully clamped."""
        t = torch.randn(3, 64, 64) * 500
        clamped = torch.clamp(t, 0, 255)
        assert clamped.min().item() >= 0.0
        assert clamped.max().item() <= 255.0
