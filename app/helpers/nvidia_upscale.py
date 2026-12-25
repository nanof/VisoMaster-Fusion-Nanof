"""Upscaling with NVIDIA's Video Super Resolution (optional ``nvidia-vfx``).

Used on source frames that are smaller than the input resolution target.
"""

from __future__ import annotations

import threading
from typing import Any, Callable

import numpy as np

from app.helpers.nvidia_framegen import bgr_to_gpu_rgb, gpu_rgb_to_bgr


class NvidiaUpscaler:
    """Upscales BGR uint8 HWC frames to any larger size.

    Loading takes seconds but is done once: later size changes are immediate.
    """

    def __init__(
        self, device_index: int = 0, on_ready: Callable[[], None] | None = None
    ) -> None:
        self._device_index = int(device_index)
        self._on_ready = on_ready
        self._lock = threading.Lock()
        self._effect: Any = None
        self._loading = False
        self._closed = False
        self._error: Exception | None = None

    @property
    def ready(self) -> bool:
        return self._effect is not None

    def load_in_background(self) -> None:
        """Start loading once; ``on_ready`` is called from the loader thread."""
        if self._loading or self._closed or self._error or self.ready:
            return
        self._loading = True
        threading.Thread(
            target=self._background_load, name="NvidiaUpscalerLoad", daemon=True
        ).start()

    def _background_load(self) -> None:
        try:
            with self._lock:
                self._ensure_loaded()
        except Exception:
            return  # already reported by _ensure_loaded
        finally:
            self._loading = False
        if self._on_ready is not None:
            self._on_ready()

    def upscale(self, frame: np.ndarray, width: int, height: int) -> np.ndarray:
        """``frame`` at ``width`` x ``height``; waits for the model to load."""
        import torch

        with self._lock, torch.inference_mode():
            effect = self._ensure_loaded()
            effect.output_width = int(width)
            effect.output_height = int(height)
            result = effect.run(bgr_to_gpu_rgb(frame, self._device_index))
            # The output memory belongs to the effect: copy it before the next run.
            return gpu_rgb_to_bgr(torch.from_dlpack(result.image))

    def close(self) -> None:
        with self._lock:
            self._closed = True
            effect, self._effect = self._effect, None
            if effect is not None:
                effect.close()

    def _ensure_loaded(self) -> Any:
        if self._closed:
            raise RuntimeError("the NVIDIA upscaler was unloaded")
        if self._error is not None:
            raise self._error
        if self._effect is None:
            effect = None
            try:
                from nvvfx import VideoSuperRes

                effect = VideoSuperRes(
                    VideoSuperRes.QualityLevel.HIGH, device=self._device_index
                )
                effect.output_width, effect.output_height = 1280, 720
                effect.load()
            except Exception as e:
                # Once: a missing package or an unsupported GPU fails on every frame.
                self._error = e
                print(f"[WARN] NVIDIA upscaling is not working: {e}")
                if effect is not None:
                    effect.close()
                raise
            self._effect = effect
        return self._effect
