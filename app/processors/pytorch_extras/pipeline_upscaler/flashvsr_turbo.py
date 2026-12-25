"""FlashVSR+ Turbo: upscale a finished video in streamed blocks of 16 frames.

Unlike the other pipeline upscalers it needs the following frames, so it cannot
answer frame by frame: it runs once over the recorded file.
"""

from __future__ import annotations

import gc
import threading
from itertools import islice
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

import numpy as np

from app.processors.pytorch_extras.pipeline_upscaler.paths import (
    assets_error_message,
    assets_ready,
    deps_error_message,
    flashvsr_prompt_path,
    flashvsr_tcdecoder_path,
    flashvsr_turbo_dit_path,
    flashvsr_turbo_lq_proj_path,
    missing_python_deps,
)
from app.processors.pytorch_extras.pipeline_upscaler.scale import (
    PIPELINE_UPSCALER_TYPE_FLASHVSR_TURBO,
)

# The attention windows need canvas sides that are multiples of this.
CANVAS_MULTIPLE = 128
BLOCK_LATENTS = 4
BLOCK_FRAMES = BLOCK_LATENTS * 4

# Peak VRAM of the whole pass (weights included) as (GiB, GiB per canvas
# megapixel), fitted to runs from 640x768 to 1280x2304 on an RTX 5070 Ti.
# Windows does not raise an out-of-memory error when it runs out: it swaps to
# system memory and gets many times slower, so the size is chosen beforehand.
_VRAM_RESIDENT_GIB = (4.0, 4.3)
# With the diffusion model moved to system memory while a block is decoded. Half
# the speed at 640x768, no difference at 1080p.
_VRAM_OFFLOAD_GIB = (3.6, 3.1)
_VRAM_MARGIN_GIB = 0.7
# Keeping it resident only pays off at small sizes: ask for more room to do it.
_VRAM_RESIDENT_MARGIN_GIB = 2.5
MIN_WORKING_SIDE = 256


def _canvas(side: int) -> int:
    return -(-int(side) // CANVAS_MULTIPLE) * CANVAS_MULTIPLE


def _fits(height: int, width: int, free_gib: float, *, offload: bool) -> bool:
    base, per_mpix = _VRAM_OFFLOAD_GIB if offload else _VRAM_RESIDENT_GIB
    margin = _VRAM_MARGIN_GIB if offload else _VRAM_RESIDENT_MARGIN_GIB
    mpix = _canvas(height) * _canvas(width) / 1e6
    return base + per_mpix * mpix + margin <= free_gib


def working_size(
    out_height: int, out_width: int, free_gib: float
) -> Optional[tuple[int, int]]:
    """Largest size up to the output that fits in ``free_gib``; None if none does."""
    scale = 1.0
    while True:
        h = max(1, round(out_height * scale))
        w = max(1, round(out_width * scale))
        if scale < 1.0 and min(h, w) < MIN_WORKING_SIDE:
            return None
        if _fits(h, w, free_gib, offload=True):
            return h, w
        scale -= 0.02


def _read_ahead(path: Path) -> None:
    """Bring a file into the system cache in one pass.

    The weights are memory-mapped, and on a hard disk those scattered reads take
    several times longer than reading the file from start to end.
    """
    with open(path, "rb", buffering=0) as f:
        while f.read(16 << 20):
            pass


class FlashVSRTurbo:
    """Loads the model once; ``upscale`` streams a whole video through it.

    ``gpu_lock`` is held while the GPU works and released while waiting for the
    next block of frames.
    """

    def __init__(self, gpu_lock: Optional[threading.Lock] = None) -> None:
        self._runner: Any = None
        self._device = "cuda:0"
        self._gpu_lock = gpu_lock if gpu_lock is not None else threading.Lock()

    @staticmethod
    def ensure_ready() -> None:
        """Download missing weights; raises with a readable reason on failure."""
        from app.processors.pytorch_extras.pipeline_upscaler.download import (
            ensure_weights,
        )

        kind = PIPELINE_UPSCALER_TYPE_FLASHVSR_TURBO
        missing = missing_python_deps(kind)
        if missing:
            raise RuntimeError(deps_error_message(kind, missing))
        ensure_weights(kind)
        if not assets_ready(kind):
            raise RuntimeError(assets_error_message(kind))

    @staticmethod
    def free_vram_gib(device: str = "cuda:0") -> float:
        import torch

        torch.cuda.empty_cache()
        return torch.cuda.mem_get_info(torch.device(device))[0] / 2**30

    def load(
        self, size: tuple[int, int], *, device: str = "cuda:0", color_fix: bool = True
    ) -> None:
        """Load the model for videos of ``size`` (height, width)."""
        from app.processors.external.flashvsr_plus.inference.loading import (
            ModelPaths,
            build_model_bundle,
        )
        from app.processors.external.flashvsr_plus.inference.presets import (
            stream_config_for_mode,
        )
        from app.processors.external.flashvsr_plus.inference.runners import (
            StreamRunner,
        )

        config = stream_config_for_mode(
            "turbo",
            device=device,
            attn_kernel="triton_block_sparse",
            cache_offload_mode="never",
            color_correction=color_fix,
            color_correction_chunk_size=4,
            # The parallel decoder needs several times more VRAM.
            tiny_decoder_mode="serial",
            decode_every=BLOCK_LATENTS,
        )
        config.offload_denoiser_for_decode = not _fits(
            *size, self.free_vram_gib(device), offload=False
        )
        for path in (flashvsr_turbo_dit_path(), flashvsr_turbo_lq_proj_path()):
            _read_ahead(path)
        bundle = build_model_bundle(
            config,
            ModelPaths(
                dit=str(flashvsr_turbo_dit_path()),
                lq_projection=str(flashvsr_turbo_lq_proj_path()),
                context=str(flashvsr_prompt_path()),
                tiny_decoder=str(flashvsr_tcdecoder_path()),
            ),
        )
        self._runner = StreamRunner(config, bundle)
        self._device = device

    def unload(self) -> None:
        import torch

        self._runner = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def upscale(
        self,
        frames: Iterable[np.ndarray],
        size: tuple[int, int],
        write: Callable[[np.ndarray], None],
    ) -> int:
        """Upscale BGR uint8 ``frames`` to ``size`` (height, width), in order.

        Calls ``write`` once per input frame and returns how many there were.
        """
        from app.processors.external.flashvsr_plus.inference.preprocessing import (
            TemporalVideoStream,
        )

        if self._runner is None:
            raise RuntimeError("FlashVSR+ Turbo is not loaded")
        writer = _FrameWriter(size, write)
        stream = TemporalVideoStream(self._blocks(frames, size), 4)
        self._gpu_lock.acquire()
        try:
            self._runner.run(stream, None, segment_writer=writer)
        finally:
            self._gpu_lock.release()
            stream.close()
        return writer.count

    def _blocks(
        self, frames: Iterable[np.ndarray], size: tuple[int, int]
    ) -> Iterator[Any]:
        """[1, 3, F, H, W] blocks in [-1, 1], enlarged and padded to the canvas."""
        # The first latent covers one frame, the others four.
        limit = BLOCK_FRAMES + 1
        source = iter(frames)
        while True:
            self._gpu_lock.release()
            try:
                batch = list(islice(source, limit))
            finally:
                self._gpu_lock.acquire()
            if not batch:
                return
            yield self._to_canvas(batch, size)
            limit = BLOCK_FRAMES

    def _to_canvas(self, batch: list[np.ndarray], size: tuple[int, int]) -> Any:
        import torch
        import torch.nn.functional as F

        h, w = size
        out = []
        for frame in batch:
            rgb = torch.from_numpy(np.ascontiguousarray(frame[..., ::-1]))
            x = rgb.to(self._device).permute(2, 0, 1)[None].float() / 127.5 - 1.0
            if x.shape[-2:] != (h, w):
                x = F.interpolate(
                    x, size=(h, w), mode="bicubic", antialias=True
                ).clamp_(-1.0, 1.0)
            x = F.pad(x, (0, _canvas(w) - w, 0, _canvas(h) - h), mode="replicate")
            out.append(x.cpu())
        return torch.stack(out, dim=2)


class _FrameWriter:
    """Receives decoded [1, 3, F, H, W] segments and hands out BGR frames."""

    def __init__(
        self, size: tuple[int, int], write: Callable[[np.ndarray], None]
    ) -> None:
        self._size = size
        self._write = write
        self.count = 0

    def append(self, video: Any) -> None:
        h, w = self._size
        video = video[0, :, :, :h, :w].float().add(1.0).mul(127.5).round()
        bgr = video.clamp_(0, 255).byte().permute(1, 2, 3, 0).flip(-1)
        for frame in bgr.cpu().numpy():
            self._write(np.ascontiguousarray(frame))
            self.count += 1
