"""In-between frames with NVIDIA's Video Frame Generation (optional ``nvidia-vfx``).

The package is proprietary and large, so it is not a requirement: the UI only
offers this method when it is installed (``pip install nvidia-vfx``). It runs on
RTX 40 and RTX 50 GPUs.
"""

from __future__ import annotations

import importlib.util
import threading
from typing import Any, Sequence

import numpy as np

NVIDIA_FRAMEGEN_METHOD = "NVIDIA (RTX 40/50)"


def is_available() -> bool:
    """True when the optional package is installed (does not import it)."""
    return importlib.util.find_spec("nvvfx") is not None


def bgr_to_gpu_rgb(frame: np.ndarray, device_index: int) -> Any:
    """BGR uint8 HWC frame as the RGB float CHW tensor in [0, 1] that nvvfx takes."""
    import torch

    # Frames read from an FFmpeg pipe are read-only, which torch warns about.
    frame = np.require(frame, requirements=["C", "W"])
    t = torch.from_numpy(frame).to(f"cuda:{device_index}")
    return t.permute(2, 0, 1).flip(0).float().div(255.0).contiguous()


def gpu_rgb_to_bgr(rgb: Any) -> np.ndarray:
    """Inverse of :func:`bgr_to_gpu_rgb`."""
    import torch

    bgr = rgb.flip(0).permute(1, 2, 0).clamp(0.0, 1.0).mul(255.0).round()
    return bgr.to(torch.uint8).contiguous().cpu().numpy()


class NvidiaFrameGenerator:
    """Interpolates BGR uint8 HWC frames. Loads on first use, reloads on a new size."""

    def __init__(self, high_quality: bool = False, device_index: int = 0) -> None:
        self._high_quality = bool(high_quality)
        self._device_index = int(device_index)
        self._lock = threading.Lock()
        self._effect: Any = None
        self._size: tuple[int, int] | None = None

    def interpolate(self, a: np.ndarray, b: np.ndarray, timestep: float) -> np.ndarray:
        return self.interpolate_many(a, b, (timestep,))[0]

    def interpolate_many(
        self, a: np.ndarray, b: np.ndarray, timesteps: Sequence[float]
    ) -> list[np.ndarray]:
        """Frames at each timestep in (0, 1) between ``a`` and ``b``."""
        if a.shape != b.shape or a.dtype != np.uint8 or b.dtype != np.uint8:
            raise ValueError("frame generation needs two uint8 frames of one shape")
        import torch

        with self._lock, torch.inference_mode():
            effect = self._ensure_loaded(a.shape[0], a.shape[1])
            t0, t1 = (
                bgr_to_gpu_rgb(a, self._device_index),
                bgr_to_gpu_rgb(b, self._device_index),
            )
            out = []
            for t in timesteps:
                result = effect.run_at_timestep(t0, t1, float(t))
                # The output memory belongs to the effect: copy it before the next run.
                out.append(gpu_rgb_to_bgr(torch.from_dlpack(result.image)))
            return out

    def close(self) -> None:
        with self._lock:
            self._release()

    def _release(self) -> None:
        effect, self._effect, self._size = self._effect, None, None
        if effect is not None:
            effect.close()

    def _ensure_loaded(self, height: int, width: int) -> Any:
        if self._effect is not None and self._size == (height, width):
            return self._effect
        self._release()
        from nvvfx import VideoFrameGeneration

        mode = VideoFrameGeneration.Mode
        effect = VideoFrameGeneration(
            mode.HIGH if self._high_quality else mode.MEDIUM,
            device=self._device_index,
        )
        try:
            effect.input_width = width
            effect.input_height = height
            effect.load()
        except Exception:
            effect.close()
            raise
        self._effect, self._size = effect, (height, width)
        return effect
