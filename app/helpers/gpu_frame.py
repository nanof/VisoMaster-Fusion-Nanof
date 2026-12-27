"""Video frames that stay in VRAM from the decoder to the frame workers."""

from __future__ import annotations

import cv2
import numpy as np
import torch


class GpuFrame:
    """A decoded RGB frame, ``uint8`` CHW in VRAM, shared by several threads.

    Its pixels must never change: ``shape`` and the arrays it gives are those of the
    HWC RGB array that it stands for.
    """

    def __init__(self, chw_rgb: torch.Tensor):
        """Call it on the CUDA stream that has queued the last work on *chw_rgb*."""
        self._chw = chw_rgb
        self._ready = (
            torch.cuda.current_stream(chw_rgb.device).record_event()
            if chw_rgb.is_cuda
            else None
        )

    @property
    def shape(self) -> tuple[int, int, int]:
        channels, height, width = self._chw.shape
        return int(height), int(width), int(channels)

    def tensor(self, device: torch.device | str | None = None) -> torch.Tensor:
        """The CHW tensor itself, for work queued on the current CUDA stream."""
        chw = self._chw
        if self._ready is not None:
            stream = torch.cuda.current_stream(chw.device)
            stream.wait_event(self._ready)
            # The memory belongs to the stream that made the frame, which could
            # otherwise reuse it while this one still reads it.
            chw.record_stream(stream)
        return chw if device is None else chw.to(device)

    def copy_tensor(self, device: torch.device | str) -> torch.Tensor:
        """A CHW tensor on *device* that the caller may paint on."""
        return self.tensor().to(device, copy=True)

    def region(self, top: int, bottom: int, left: int, right: int) -> np.ndarray:
        chw = self.tensor()[:, top:bottom, left:right]
        return chw.permute(1, 2, 0).contiguous().cpu().numpy()

    def every(self, step: int) -> np.ndarray:
        """One pixel in *step* in each direction."""
        chw = self.tensor()[:, ::step, ::step]
        return chw.permute(1, 2, 0).contiguous().cpu().numpy()

    def rgb(self) -> np.ndarray:
        return self._interleave((0, 1, 2))

    def bgr(self) -> np.ndarray:
        return self._interleave((2, 1, 0))

    def _interleave(self, order: tuple[int, int, int]) -> np.ndarray:
        # On the CPU: this also runs after an error, perhaps for lack of VRAM.
        planes = self.tensor().cpu().numpy()
        return cv2.merge([planes[i] for i in order])
