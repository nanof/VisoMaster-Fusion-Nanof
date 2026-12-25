Vendored inference code from [FlashVSR_Plus](https://github.com/OpenImagingLab/FlashVSR_Plus)
(Apache-2.0), commit `b515ffc6dba57fdc9ad84c66cadd87d05f27590a`. Weights (`ruchangyao/FlashVSR_plus` on Hugging Face) are
downloaded on demand into `model_assets/flashvsr/turbo/`; the tiny decoder and the
prompt are shared with FlashVSR v1.1.
Only `inference/`, `models/`, `model_io/` and `flashvsr_attn/` (from
`operators/flashvsr_attn/`) are kept.
Local patches: absolute imports under this package instead of the top-level names
`inference`, `models`, `model_io` and `flashvsr_attn`; Wan VAE, CLI, pipeline and video
file input/output removed (the app uses `StreamRunner` directly);
`offload_denoiser_for_decode` can keep the DiT on the GPU while a segment is decoded;
`WaveletColorCorrector` can compute on a device other than its input's; the Triton
kernel is detected by the presence of `triton`.
