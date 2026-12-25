import os
from pathlib import Path

models_dir = Path(__file__).resolve().parent.parent.parent / "model_assets"
# ensure ref-ldm paths exist
refldm_ckpts_path = models_dir / "ref-ldm_embedding/ckpts"
os.makedirs(refldm_ckpts_path, exist_ok=True)

# Ensure all grouped model subfolders exist up front. Created here so the
# destinations exist regardless of how models arrive (download vs. copy-in).
# The downloader also creates parent dirs on demand (belt-and-suspenders).
for _sub in (
    "alphaface",
    "swap_512",
    "matting",
    "sam2",
    "sr_extra",
    "interp",
    "parsing",
    "pytorch_weights",
    "liveportrait_onnx",
    "performrecast_onnx",
    "musetalk",
    "musetalk/musetalkV15",
    "musetalk/sd-vae",
    "musetalk/whisper",
    "musetalk/cache",
    "osdface",
    "flashvsr",
    "seedvr2",
    "hypir",
    "pmrf",
):
    os.makedirs(models_dir / _sub, exist_ok=True)

assets_repo = "https://github.com/visomaster/visomaster-assets/releases/download"
alphaface_repo = (
    "https://github.com/kodek4/VisoMaster-Fusion/releases/download/alphaface-model-v1"
)
tufa_repo = "https://github.com/Glat0s/TUFA-onnx/releases/download/v0.0.1"
orformer_repo = "https://github.com/Glat0s/ORFormer-onnx/releases/download/v0.0.1"
# HRFFA and its DEIMv2-Wholebody49 head detector are linked straight at the
# author's release instead of being re-hosted like tufa_repo / orformer_repo.
# HRFFA ships the students under MIT but asks distributors to check the
# derived-work terms of the DINOv3 teacher first; linking upstream means we never
# redistribute the weights, so that question does not arise.
hrffa_repo = (
    "https://github.com/PINTO0309/High-Angle_Robust_Fast_FaceAlignment"
    "/releases/download/weights"
)
# YawNet, by the same author, linked upstream for the same reason as hrffa_repo.
# MIT, and trained on a synthetic set, so there is no teacher-licence question.
yawnet_repo = "https://github.com/PINTO0309/YawNet/releases/download/resources"
osdface_repo = "https://github.com/Glat0s/OSDFace-onnx/releases/download/v0.0.1"

arcface_mapping_model_dict = {
    "Inswapper128": "Inswapper128ArcFace",
    "AlphaFace": "Inswapper128ArcFace",
    "InStyleSwapper256 Version A": "Inswapper128ArcFace",
    "InStyleSwapper256 Version B": "Inswapper128ArcFace",
    "InStyleSwapper256 Version C": "Inswapper128ArcFace",
    "DeepFaceLive (DFM)": "Inswapper128ArcFace",
    "SimSwap512": "SimSwapArcFace",
    "SimSwap512-CrossFace": "Inswapper128ArcFace",
    "GhostFace-v1": "GhostArcFace",
    "GhostFace-v2": "GhostArcFace",
    "GhostFace-v3": "GhostArcFace",
    # Logical key: same w600k ONNX as Inswapper128ArcFace, fixed arcface_112_v2 align.
    "HyperSwap-v1": "HyperSwapArcFace",
    "HyperSwap-v2": "HyperSwapArcFace",
    "HyperSwap-v3": "HyperSwapArcFace",
    "ReHiFace-S": "Inswapper128ArcFace",
    "CSCS": "CSCSArcFace",
    "BlendSwap-256": "Inswapper128ArcFace",
    "UniFace-256": "Inswapper128ArcFace",
}

detection_model_mapping = {
    "RetinaFace": "RetinaFace",
    "SCRFD": "SCRFD2.5g",
    "Yolov8": "YoloFace8n",
    "Yunet": "YunetN",
    "Yunet-2023": "Yunet2023Mar",
    "Yolov11 VR180": "YoloFace11nVR180",
    "Yolov12 VR180": "YoloFace12nVR180",
}

landmark_model_mapping = {
    "5": "FaceLandmark5",
    "68": "FaceLandmark68",
    "3d68": "FaceLandmark3d68",
    "98": "FaceLandmark98",
    "106": "FaceLandmark106",
    "203": "FaceLandmark203",
    "478": "FaceLandmark478",
    "tufa98": "FaceLandmarkTUFA98",
    "orformer98": "FaceLandmarkORFormer98",
    # TUFA's own dense 314-point set — not a dataset topology, hence its own
    # converter (faceutil.convert_face_landmark_314_to_5).
    "tufa314": "FaceLandmarkTUFA314",
    # ibug68, the same topology as FaceLandmark68 (2dfan4), so it reuses
    # faceutil.convert_face_landmark_68_to_5. This mode also drives a second graph,
    # DEIMv2Wholebody49Head, for the whole-head box it crops from; that dependency is
    # force-loaded by FaceLandmarkDetectors the way 478 force-loads FaceBlendShapes,
    # and is deliberately NOT in this table (it is not a landmark model and must not
    # become the value control_actions loads/unloads for the mode).
    "hrffa": "FaceLandmarkHRFFA",
}

# Logical restorer name -> constituent ONNX sessions (unload/load as a group).
compound_models_mapping: dict[str, tuple[str, ...]] = {
    "OSDFace": (
        "OSDFacePromptEncoder",
        "OSDFaceVAEEncoder",
        "OSDFaceUNet",
        "OSDFaceVAEDecoder",
    ),
}

# Point count per landmark_model_mapping key. The mode string used to double as the
# count ("98", "203", ...); the named modes broke that, so callers that need a count
# (e.g. building a zero placeholder for a failed detection) look it up here.
landmark_point_counts = {
    "5": 5,
    "68": 68,
    "3d68": 68,
    "98": 98,
    "106": 106,
    "203": 203,
    "478": 478,
    "tufa98": 98,
    "orformer98": 98,
    "tufa314": 314,
    "hrffa": 68,
}

# Models listed here get trt_fp16_enable=True on the TensorRT EP.
#
# DO NOT add FaceLandmarkTUFA98, FaceLandmarkTUFA314 or FaceLandmarkORFormer98. All
# were measured under the exact options in ModelsProcessor.trt_ep_options and all fail
# in fp16:
#   * TUFA fails SILENTLY — the fp16 engine builds and runs 1.9x faster while
#     emitting ~69 px of error on a 256 px crop. That is garbage, not precision
#     loss. The 314-point export is the same graph with a longer prompt constant, so
#     it inherits this.
#   * ORFormer fails LOUDLY — the fp16 build never produces an engine.
# FaceLandmarkHRFFA and DEIMv2Wholebody49Head are absent for the same reason, but
# unmeasured rather than measured: HRFFA-vitt is a ViT regression head (the shape that
# fails silently for TUFA) and DEIMv2 is a DETR-style decoder (the shape whose fp16
# build killed ORFormer). Both are cheap enough in fp32 that guessing is not worth the
# risk of a silent ~70 px error. Measure before adding either.
# YawNet is absent on the same unmeasured grounds: it is a tiny CNN, but its output is
# a unit biternion whose ANGLE is the product, so a small fp16 drift in (cos, sin) is a
# silently wrong pose rather than a visible artefact. It costs ~0.3 ms in fp32.
#
# Also measured on an RTX 5070 Ti (fp16 vs an fp32 CPU reference) and kept out:
#   * GPENBFR256 / GPENBFR512: ~25 dB, skin detail is visibly smoothed away.
#   * PerformRecastMotionExtractor: NaN poses on some ordinary faces.
#   * OSDFacePromptEncoder: 24 dB against 30 dB in fp32.

# Restauradores (nombre en la UI) → ajustes globales (main_window.control) que deben cumplirse.
# Se aplican al elegir el tipo o al activar el restorer si ya estaba seleccionado.
RESTORER_REQUIRED_CONTROL_SETTINGS = {
    "DMDNet": {
        "LandmarkDetectToggle": True,
        "LandmarkDetectModelSelection": "106",
    },
    "DMDNet FP16": {
        "LandmarkDetectToggle": True,
        "LandmarkDetectModelSelection": "106",
    },
}

# Modelos TensorRT nativos (.engine); mismos campos que en models_list cuando haya entradas.
models_trt_list: list = []

fp16_safe_models_list = [
    # --- LivePortrait ---
    "LivePortraitAppearanceFeatureExtractor",
    "LivePortraitStitchingEye",
    "LivePortraitStitchingLip",
    "LivePortraitStitching",
    "LivePortraitWarpingSpade",
    # --- PerformRecast ---
    # Only F is fp16-safe (M returns NaN, see above). We tried building W (warping_module) and G
    # (spade_generator) as mixed-precision fp16 TensorRT engines from the fp32
    # ONNX, but in practice fp16 makes the generator emit degenerate / black
    # faces on many ordinary frames (the 5-D grid_sample / SPADE paths overflow
    # in fp16) — so at the natural ~2.3 crop scale far too many frames had to be
    # skipped. This is exactly the caveat documented upstream, so W/G are kept
    # fp32 (intentionally absent from this list). Do NOT add them back.
    "PerformRecastAppearanceFeatureExtractor",
    # --- Detectors ---
    "RetinaFace",
    "SCRFD2.5g",
    "YoloFace8n",
    "YoloFace11nVR180",
    "YoloFace12nVR180",
    "YunetN",
    # --- Masking ---
    "FaceParser",
    "Occluder",
    "MODNet",
    # --- Attributes ---
    "GenderAge",
    "FaceReaging",
    # --- Upscaling ---
    "RealEsrganx2Plus",
    "RealEsrganx4Plus",
    "RealEsrx4v3",
    "BSRGANx2",
    "BSRGANx4",
    "UltraSharpx4",
    "UltraMixx4",
    "SPANx4Nomo",
    "SPANFx4Mssim",
    # --- Colors ---
    "DeoldifyArt",
    "DeoldifyStable",
    "DeoldifyVideo",
    "DDColorArt",
    "DDcolor",
    # --- Landmarks ---
    "FaceLandmark5",
    "FaceLandmark68",
    "FaceLandmark98",
    "FaceLandmark106",
    "FaceLandmark203",
    "FaceLandmark478",
    "FaceBlendShapes",
    # --- Restorers ---
    "GPENBFR256FP16",
    "CodeFormer",
    "VQFRv2",
    "RestoreFormerPlusPlus",
    "RestoreFormerFP16",
    "OSDFaceVAEEncoder",
    "OSDFaceVAEDecoder",
    # --- Recognition ---
    "Inswapper128ArcFace",
    "SimSwapArcFace",
    "GhostArcFace",
    "CSCSArcFace",
    "CSCSIDArcFace",
    # --- Denoiser ---
    "RefLDMVAEEncoder",
    "RefLDMVAEDecoder",
    "RefLDM_UNET_EXTERNAL_KV",
    # --- Texture ---
    "combo_relu3_3_relu3_1",
    # --- Swappers ---
    "AlphaFace",
    "InStyleSwapper256 Version A",
    "InStyleSwapper256 Version B",
    "InStyleSwapper256 Version C",
    "GhostFacev1",
    "GhostFacev2",
    "GhostFacev3",
    "CSCS",
    # FaceFusion HyperSwap ONNX exports are fp16 (ResearchRAIL).
    "HyperSwapv1",
    "HyperSwapv2",
    "HyperSwapv3",
]

# Models exported with the batch size fixed to 1 whose graph works with any batch.
# The loader builds a sidecar (``*.batch.onnx``) with a free batch dimension; without
# it every batched run is rejected. See ModelsProcessor._ensure_dynamic_batch_onnx.
dynamic_batch_onnx_models = [
    "LivePortraitMotionExtractor",
]

# Models whose ONNX graph must be shape-inferred (with a static batch=1) before
# the TensorRT EP can build an engine. The PerformRecast warping module contains
# 5-D GridSample nodes whose outputs have no static shape, which makes the TRT EP
# abort with "has no shape specified. Please run shape inference on the onnx
# model first." The loader transparently builds a cached, shape-inferred sidecar
# (``*.trtshape.onnx``) for these models. See ModelsProcessor._ensure_trt_ready_onnx.
tensorrt_shape_infer_models = [
    "PerformRecastWarpingModule",
    "AlphaFace",
]

models_list = [
    {
        "model_name": "Inswapper128",
        "local_path": f"{models_dir}/inswapper_128.fp16.onnx",
        "hash": "6d51a9278a1f650cffefc18ba53f38bf2769bf4bbff89267822cf72945f8a38b",
        "url": f"{assets_repo}/v0.1.0/inswapper_128.fp16.onnx",
    },
    {
        # FP32 graph; the TensorRT EP casts it to FP16 via fp16_safe_models_list.
        "model_name": "AlphaFace",
        "local_path": f"{models_dir}/alphaface/alphaface_swapper_fused_norm.onnx",
        "hash": "5514d967ab6cc27e1b0edc092e05ee97d235adccb4da68574a9b1a1e221a4c6a",
        "url": f"{alphaface_repo}/alphaface_swapper_fused_norm.onnx",
    },
    {
        "model_name": "InStyleSwapper256 Version A",
        "local_path": f"{models_dir}/InStyleSwapper256_Version_A.fp16.onnx",
        "url": f"{assets_repo}/v0.1.0/InStyleSwapper256_Version_A.fp16.onnx",
        "hash": "0e0ef024b935abca69fd367a385200ed46b83a3cc618287ffe89440e2cc646da",
    },
    {
        "model_name": "InStyleSwapper256 Version B",
        "local_path": f"{models_dir}/InStyleSwapper256_Version_B.fp16.onnx",
        "url": f"{assets_repo}/v0.1.0/InStyleSwapper256_Version_B.fp16.onnx",
        "hash": "0870b6c75eaea239bdd72b6c6d0910cb285310736e356c17a2cd67a961738116",
    },
    {
        "model_name": "InStyleSwapper256 Version C",
        "local_path": f"{models_dir}/InStyleSwapper256_Version_C.fp16.onnx",
        "url": f"{assets_repo}/v0.1.0/InStyleSwapper256_Version_C.fp16.onnx",
        "hash": "6eaefc04cfb1461222ab72a814ad5b5673ab1af4267f7eb9054e308797567cde",
    },
    {
        "model_name": "SimSwap512",
        "local_path": f"{models_dir}/simswap_512_unoff.onnx",
        "hash": "08c6ca9c0a65eff119bea42686a4574337141de304b9d26e2f9d11e78d9e8e86",
        "url": f"{assets_repo}/v0.1.0/simswap_512_unoff.onnx",
    },
    {
        "model_name": "GhostFacev1",
        "local_path": f"{models_dir}/ghost_unet_1_block.onnx",
        "hash": "304a86bccb325e7fcf5ab4f4f84ba5172e319bccc9de15d299bb436746e2e024",
        "url": f"{assets_repo}/v0.1.0/ghost_unet_1_block.onnx",
    },
    {
        "model_name": "GhostFacev2",
        "local_path": f"{models_dir}/ghost_unet_2_block.onnx",
        "hash": "25b72c107aabe27fc65ac5bf5377e58eda0929872d4dd3de5d5a9edefc49fa9f",
        "url": f"{assets_repo}/v0.1.0/ghost_unet_2_block.onnx",
    },
    {
        "model_name": "GhostFacev3",
        "local_path": f"{models_dir}/ghost_unet_3_block.onnx",
        "hash": "f471d4f322903da2bca360aa0d7ab9922e3b0001d683f825ca6b15d865382935",
        "url": f"{assets_repo}/v0.1.0/ghost_unet_3_block.onnx",
    },
    {
        "model_name": "HyperSwapv1",
        "local_path": f"{models_dir}/hyperswap_1a_256.onnx",
        "hash": "c0e98a8a03a238f461ed3d2570e426b49f46745ee400854a60dceeb70c246add",
        "url": "https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1a_256.onnx",
    },
    {
        "model_name": "HyperSwapv2",
        "local_path": f"{models_dir}/hyperswap_1b_256.onnx",
        "hash": "5124031789c42f71b9558fb71954ef7aedb6da7ed9fac79293e23c61a792a73e",
        "url": "https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1b_256.onnx",
    },
    {
        "model_name": "HyperSwapv3",
        "local_path": f"{models_dir}/hyperswap_1c_256.onnx",
        "hash": "5528c2d76fe9986c99d829278987ef9f3a630cb606db7628d02b57b330f406a5",
        "url": "https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1c_256.onnx",
    },
    {
        "model_name": "BlendSwap256",
        "local_path": f"{models_dir}/blendswap_256.onnx",
        "hash": "",
        "url": "https://huggingface.co/facefusion/models-3.0.0/resolve/main/blendswap_256.onnx",
    },
    {
        "model_name": "UniFace256",
        "local_path": f"{models_dir}/uniface_256.onnx",
        "hash": "",
        "url": "https://huggingface.co/facefusion/models-3.0.0/resolve/main/uniface_256.onnx",
    },
    {
        "model_name": "ReHiFaceS",
        "local_path": f"{models_dir}/hififace_unofficial_256.onnx",
        "hash": "9de9751617976195114d7f067b9b6cf933748363355cf473cab2da57a739c2ef",
        "url": "https://huggingface.co/facefusion/models-3.1.0/resolve/main/hififace_unofficial_256.onnx",
    },
    {
        "model_name": "CrossFaceHiFaceS",
        "local_path": f"{models_dir}/crossface_hififace.onnx",
        "hash": "dfb75f960cb8ef1967a82838e64963b9ff621c4af3e22f9fda48ad958dddec9a",
        "url": "https://huggingface.co/facefusion/models-3.4.0/resolve/main/crossface_hififace.onnx",
    },
    {
        "model_name": "CSCS",
        "local_path": f"{models_dir}/cscs_256.onnx",
        "hash": "664f8f7cab655b825fe8cf57ab90bfbcbb0acf75eab8e7771c824f18bdb28b67",
        "url": f"{assets_repo}/v0.1.0/cscs_256.onnx",
    },
    {
        "model_name": "RetinaFace",
        "local_path": f"{models_dir}/det_10g.onnx",
        "hash": "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
        "url": f"{assets_repo}/v0.1.0/det_10g.onnx",
    },
    {
        "model_name": "SCRFD2.5g",
        "local_path": f"{models_dir}/scrfd_2.5g_bnkps.onnx",
        "hash": "bc24bb349491481c3ca793cf89306723162c280cb284c5a5e49df3760bf5c2ce",
        "url": f"{assets_repo}/v0.1.0/scrfd_2.5g_bnkps.onnx",
    },
    {
        "model_name": "YoloFace8n",
        "local_path": f"{models_dir}/yoloface_8n.onnx",
        "hash": "84d5bb985b0ea75fc851d7454483897b1494c71c211759b4fec3a22ac196d206",
        "url": f"{assets_repo}/v0.1.0/yoloface_8n.onnx",
    },
    {
        "model_name": "YunetN",
        "local_path": f"{models_dir}/yunet_n_640_640.onnx",
        "hash": "9e65c0213faef0173a3d2e05156b4bf44a45cde598bdabb69203da4a6b7ad61e",
        "url": f"{assets_repo}/v0.1.0/yunet_n_640_640.onnx",
    },
    {
        # Yolov11-face trained at 960×960 for VR180 face detection. Unlike the
        # other detectors it outputs no facial keypoints (output0: [1,5,N] =
        # cx,cy,w,h,score); landmarks are synthesised from the bbox downstream.
        "model_name": "YoloFace11nVR180",
        "local_path": f"{models_dir}/yoloface_11n-vr180.onnx",
        "hash": "7572f27c2930ff83d24f95fb4b6321ea0d7f5883cb40ed647fa80889e8d4e4d8",
        "url": "https://github.com/Glat0s/yolo-face/releases/download/vr/yoloface_11n-vr180.onnx",
    },
    {
        # Yolov12-face trained at 640×640 for VR180 face detection. Unlike the
        # other detectors it outputs no facial keypoints (output0: [1,5,N] =
        # cx,cy,w,h,score); landmarks are synthesised from the bbox downstream.
        "model_name": "YoloFace12nVR180",
        "local_path": f"{models_dir}/yoloface_12n-vr180.onnx",
        "hash": "8d5e9187fe5aa8f95be7a3267802639299fb39df969407d22bc379eed9aaf1e1",
        "url": "https://github.com/Glat0s/yolo-face/releases/download/vr/yoloface_12n-vr180.onnx",
    },
    {
        "model_name": "FaceLandmark5",
        "local_path": f"{models_dir}/res50.onnx",
        "hash": "025db4efa3f7bef9911adc8eb92663608c682696a843cc7e1116d90c223354b5",
        "url": f"{assets_repo}/v0.1.0/res50.onnx",
    },
    {
        "model_name": "FaceLandmark68",
        "local_path": f"{models_dir}/2dfan4.onnx",
        "hash": "1ceedb108439c7d7b3f92cfa2b25bdc69a1f5f6c8b41da228cb283ca98d4181d",
        "url": f"{assets_repo}/v0.1.0/2dfan4.onnx",
    },
    {
        "model_name": "FaceLandmark3d68",
        "local_path": f"{models_dir}/1k3d68.onnx",
        "hash": "df5c06b8a0c12e422b2ed8947b8869faa4105387f199c477af038aa01f9a45cc",
        "url": f"{assets_repo}/v0.1.0/1k3d68.onnx",
    },
    {
        "model_name": "FaceLandmark98",
        "local_path": f"{models_dir}/peppapig_teacher_Nx3x256x256.onnx",
        "hash": "d4aa6dbd0081763a6eef04bf51484175b6a133ed12999bdc83b681a03f3f87d2",
        "url": f"{assets_repo}/v0.1.0/peppapig_teacher_Nx3x256x256.onnx",
    },
    {
        "model_name": "FaceLandmark106",
        "local_path": f"{models_dir}/2d106det.onnx",
        "hash": "f001b856447c413801ef5c42091ed0cd516fcd21f2d6b79635b1e733a7109dbf",
        "url": f"{assets_repo}/v0.1.0/2d106det.onnx",
    },
    {
        "model_name": "FaceLandmark203",
        "local_path": f"{models_dir}/landmark.onnx",
        "hash": "31d22a5041326c31f19b78886939a634a5aedcaa5ab8b9b951a1167595d147db",
        "url": f"{assets_repo}/v0.1.0/landmark.onnx",
    },
    {
        "model_name": "FaceLandmark478",
        "local_path": f"{models_dir}/face_landmarks_detector_Nx3x256x256.onnx",
        "hash": "6d7932bdefc38871f57dd915b8c723d855e599f29cf4cdf19616fb35d0ed572e",
        "url": f"{assets_repo}/v0.1.0/face_landmarks_detector_Nx3x256x256.onnx",
    },
    {
        "model_name": "FaceLandmarkTUFA98",
        "local_path": f"{models_dir}/tufa_vits8_256_98pt.onnx",
        "hash": "cf8fab1d1e748b3a4b9f7e8421620659b0219d4c6a69792438086c6d610e52cc",
        "url": f"{tufa_repo}/tufa_vits8_256_98pt.onnx",
    },
    {
        # Same TUFA weights as above, exported with the 314-point structure prompt
        # frozen into the graph. TUFA queries a point by its anchor position in a
        # canonical mean face, so one checkpoint serves any topology; the ViT-S/8
        # encoder dominates the cost and the extra decoder queries are essentially free.
        # This 314-point set is TUFA's own dense definition, NOT a dataset topology.
        # Input: RGB float32 [0,1], NCHW 1x3x256x256. Output "landmarks" (1,314,2) is
        # NORMALISED — multiply by 256. NOT fp16-safe.
        "model_name": "FaceLandmarkTUFA314",
        "local_path": f"{models_dir}/tufa_vits8_256_314pt.onnx",
        "hash": "0e848e4e1a8ce18404f9c42bc83ecd08c048ffda16d061dd7f21e98c967f971c",
        "url": f"{tufa_repo}/tufa_vits8_256_314pt.onnx",
    },
    {
        "model_name": "FaceLandmarkORFormer98",
        "local_path": f"{models_dir}/orformer_hgnet_wflw_98pt_256.onnx",
        "hash": "219835e107a44cebf73ce3b8d592b0ed8e2f25400bee918e8fccab36fbb43f1b",
        "url": f"{orformer_repo}/orformer_hgnet_wflw_98pt_256.onnx",
    },
    {
        # HRFFA (High-Angle Robust Fast FaceAlignment), 68-point ibug topology — the
        # same layout FaceLandmark68 (2dfan4) emits, so it reuses
        # faceutil.convert_face_landmark_68_to_5.
        # Trained on WHOLE-HEAD crops, not face crops — hence DEIMv2Wholebody49Head
        # below. Feeding it a face-tight crop is out of distribution.
        # Input "images": RGB float32, NCHW 1x3x256x256, center05 normalised
        # ((x/255 - 0.5) / 0.5). Output "points" (1,68,2) NORMALISED — multiply by 256.
        # NOT fp16-safe: see the note above fp16_safe_models_list.
        "model_name": "FaceLandmarkHRFFA",
        "local_path": f"{models_dir}/hrffa_vitt_ibug68_1x3x256x256.onnx",
        "hash": "f849af432427ae6d2e9fc1ce2d9bd27134af6e2e3a00060d0d7d312ccfc1d602",
        "url": f"{hrffa_repo}/hrffa_vitt_ibug68_1x3x256x256.onnx",
    },
    {
        # DEIMv2-Wholebody49 head detector — not a face detector and deliberately
        # absent from FaceDetectors.detector_map. It exists only to give
        # FaceLandmarkHRFFA the whole-head box it crops from.
        # Input "images": RGB float32 /255 (no mean/std), NCHW with a fixed H/W read
        # off the graph, produced by a DIRECT resize. Output "label_xyxy_score"
        # (1,Q,6) = (class, x1, y1, x2, y2, score). Class 7 = head. NOT fp16-safe.
        "model_name": "DEIMv2Wholebody49Head",
        "local_path": (
            f"{models_dir}/deimv2_hgnetv2_n_wholebody49_boxes_only_webgpu.onnx"
        ),
        "hash": "f24d8fa18583c75ce8d802e3d983af9d13a07fdc294267968a206dc79df85d36",
        "url": (f"{hrffa_repo}/deimv2_hgnetv2_n_wholebody49_boxes_only_webgpu.onnx"),
    },
    {
        # YawNet — full-circle (360 deg) head-yaw regression. The 5-landmark
        # faceutil.calc_face_yaw_pitch saturates near +-90 and reads a rear view as
        # roughly frontal; this model can tell a profile from a head facing away.
        # Like HRFFA it wants a whole-head crop and shares DEIMv2Wholebody49Head.
        # 128 px kappa student. Input "images": RGB float32 NCHW 1x3x128x128,
        # center05 ((x/255 - 0.5) / 0.5), squashed to the square (no letterbox).
        # Outputs: "cos_sin" (1, 2) and "kappa" (1).
        # Angle: deg = (degrees(atan2(sin, cos)) + 360) % 360; then mirror
        # deg = (360 - deg) % 360. 0 = facing camera, 90 = subject's right,
        # 180 = facing away, 270 = left. NOT fp16-safe (see the note above).
        "model_name": "YawNet",
        "local_path": (
            f"{models_dir}/yawnet_distill_128_unified_v6u_kappa_1x3x128x128.onnx"
        ),
        "hash": "08e5ecf68e6688fac5fba1de997f283fbd71cd3fdd2794261dc57e2de55314f8",
        "url": (f"{yawnet_repo}/yawnet_distill_128_unified_v6u_kappa_1x3x128x128.onnx"),
    },
    {
        "model_name": "FaceBlendShapes",
        "local_path": f"{models_dir}/face_blendshapes_Nx146x2.onnx",
        "hash": "79065a18016da3b95f71247ff9ade3fe09b9124903a26a1af85af6d9e2a4faf3",
        "url": f"{assets_repo}/v0.1.0/face_blendshapes_Nx146x2.onnx",
    },
    {
        "model_name": "Inswapper128ArcFace",
        "local_path": f"{models_dir}/w600k_r50.onnx",
        "hash": "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
        "url": f"{assets_repo}/v0.1.0/w600k_r50.onnx",
    },
    {
        "model_name": "SimSwapArcFace",
        "local_path": f"{models_dir}/simswap_arcface_model.onnx",
        "hash": "58949c864ab4a89012aaefc117f1ab8548c5f470bbc3889474bca13a412fc843",
        "url": f"{assets_repo}/v0.1.0/simswap_arcface_model.onnx",
    },
    {
        "model_name": "GhostArcFace",
        "local_path": f"{models_dir}/ghost_arcface_backbone.onnx",
        "hash": "18bb8057d1cd3ca39411b8a4dde485fa55783e08ceecaf2352f551ca39cd1357",
        "url": f"{assets_repo}/v0.1.0/ghost_arcface_backbone.onnx",
    },
    {
        "model_name": "CSCSArcFace",
        "local_path": f"{models_dir}/cscs_arcface_model.onnx",
        "hash": "cd81a1745a736402d100d32c362918aee46d9a3f58c9c5ecbf0e415cf2df9dc0",
        "url": f"{assets_repo}/v0.1.0/cscs_arcface_model.onnx",
    },
    {
        "model_name": "CSCSIDArcFace",
        "local_path": f"{models_dir}/cscs_id_adapter.onnx",
        "hash": "288ee88fa208e64846261f9c16f19362db000074b2f4c9000ea49b2311a6d55b",
        "url": f"{assets_repo}/v0.1.0/cscs_id_adapter.onnx",
    },
    {
        "model_name": "GFPGANv1.4",
        "local_path": f"{models_dir}/GFPGANv1.4.onnx",
        "hash": "6548e54cbcf248af385248f0c1193b359c37a0f98b836282b09cf48af4fd2b73",
        "url": f"{assets_repo}/v0.1.0/GFPGANv1.4.onnx",
    },
    {
        "model_name": "GFPGAN1024",
        "local_path": f"{models_dir}/gfpgan-1024.onnx",
        "hash": "ee8dd6415e388b3a410689d5d9395a2bf50b5973b588421ebfa57bc266f19e24",
        "url": "https://github.com/Glat0s/GFPGAN-1024-onnx/releases/download/v0.0.1/gfpgan-1024.onnx",
    },
    {
        "model_name": "GPENBFR256",
        "local_path": f"{models_dir}/GPEN-BFR-256.onnx",
        "hash": "aa5bd3ab238640a378c59e4a560f7a7150627944cf2129e6311ae4720e833271",
        "url": f"{assets_repo}/v0.1.0/GPEN-BFR-256.onnx",
    },
    {
        "model_name": "GPENBFR256FP16",
        "local_path": f"{models_dir}/GPEN-BFR-256.fp16.onnx",
        "hash": "30cdded7d14c4dff777856e3a32251849e2e46efeee2650ced2ef5b7d8116a2a",
        "url": "https://huggingface.co/netrunner-exe/Face-Upscalers-onnx/resolve/main/GPEN-BFR-256.fp16.onnx",
    },
    {
        "model_name": "GPENBFR512",
        "local_path": f"{models_dir}/GPEN-BFR-512.onnx",
        "hash": "0960f836488735444d508b588e44fb5dfd19c68fde9163ad7878aa24d1d5115e",
        "url": f"{assets_repo}/v0.1.0/GPEN-BFR-512.onnx",
    },
    {
        "model_name": "GPENBFR1024",
        "local_path": f"{models_dir}/GPEN-BFR-1024.onnx",
        "hash": "cec8892093d7b99828acde97bf231fb0964d3fb11b43f3b0951e36ef1e192a3e",
        "url": f"{assets_repo}/v0.1.0/GPEN-BFR-1024.onnx",
    },
    {
        "model_name": "GPENBFR2048",
        "local_path": f"{models_dir}/GPEN-BFR-2048.onnx",
        "hash": "d0229ff43f979c360bd19daa9cd0ce893722d59f41a41822b9223ebbe4f89b3e",
        "url": f"{assets_repo}/v0.1.0/GPEN-BFR-2048.onnx",
    },
    {
        "model_name": "CodeFormer",
        "local_path": f"{models_dir}/codeformer_fp16.onnx",
        "hash": "9c3ae2ce2de616815815628f966cdef5d9466722434a1be00c0785ec92e2a94f",
        "url": f"{assets_repo}/v0.1.0/codeformer_fp16.onnx",
    },
    {
        "model_name": "VQFRv2",
        "local_path": f"{models_dir}/VQFRv2.fp16.onnx",
        "hash": "30c3d854c8e5c8abaf9c83c00d2466b7c3f64865d7b3b8596f56714a717ffd6f",
        "url": f"{assets_repo}/v0.1.0/VQFRv2.fp16.onnx",
    },
    {
        "model_name": "RestoreFormerPlusPlus",
        "local_path": f"{models_dir}/RestoreFormerPlusPlus.fp16.onnx",
        "hash": "e5df99ed4f501be2009ed8e708f407dd26ac400c55a43a01d8c8c157bc475b3f",
        "url": f"{assets_repo}/v0.1.0/RestoreFormerPlusPlus.fp16.onnx",
    },
    {
        "model_name": "RealEsrganx2Plus",
        "local_path": f"{models_dir}/RealESRGAN_x2plus.fp16.onnx",
        "hash": "0b1770bcb31b3a9021d4251b538da4eb47c84f42706504d44a76d17e8c267606",
        "url": f"{assets_repo}/v0.1.0/RealESRGAN_x2plus.fp16.onnx",
    },
    {
        "model_name": "RealEsrganx4Plus",
        "local_path": f"{models_dir}/RealESRGAN_x4plus.fp16.onnx",
        "hash": "0a06c68f463a14bf5563b78d77d61ba4394024e148383c4308d6d3783eac2dc5",
        "url": f"{assets_repo}/v0.1.0/RealESRGAN_x4plus.fp16.onnx",
    },
    {
        "model_name": "RealEsrx4v3",
        "local_path": f"{models_dir}/realesr-general-x4v3.onnx",
        "hash": "09b757accd747d7e423c1d352b3e8f23e77cc5742d04bae958d4eb8082b76fa4",
        "url": f"{assets_repo}/v0.1.0/realesr-general-x4v3.onnx",
    },
    {
        "model_name": "BSRGANx2",
        "local_path": f"{models_dir}/BSRGANx2.fp16.onnx",
        "hash": "ba3a43613f5d2434c853201411b87e75c25ccb5b5918f38af504e4cf3bd4df9a",
        "url": f"{assets_repo}/v0.1.0/BSRGANx2.fp16.onnx",
    },
    {
        "model_name": "BSRGANx4",
        "local_path": f"{models_dir}/BSRGANx4.fp16.onnx",
        "hash": "e1467fbe60d2846919480f55a12ddbd5c516e343685bcdeac50ddcfa1dde2f46",
        "url": f"{assets_repo}/v0.1.0/BSRGANx4.fp16.onnx",
    },
    {
        "model_name": "UltraSharpx4",
        "local_path": f"{models_dir}/4x-UltraSharp.fp16.onnx",
        "hash": "d801b7f6081746e0b2cccef407c7a8acdb95e284c89298684582a8f2b35ad0f9",
        "url": f"{assets_repo}/v0.1.0/4x-UltraSharp.fp16.onnx",
    },
    {
        "model_name": "UltraMixx4",
        "local_path": f"{models_dir}/4x-UltraMix_Smooth.fp16.onnx",
        "hash": "3b96d63c239121b1ad5992e42a2089d6b4e1185c493c6440adfeafc0a20591eb",
        "url": f"{assets_repo}/v0.1.0/4x-UltraMix_Smooth.fp16.onnx",
    },
    # SPAN (×4) ONNX: entrada/salida dinámicas [N,3,H,W] float32 en rango ~0–1 (RGB).
    {
        "model_name": "SPANx4Nomo",
        "local_path": f"{models_dir}/sr_extra/SPAN_x4_NomosUni_fp32.onnx",
        "hash": "a435b009109e72c50ce95927dab0a6dde63e594cf57ba5a18ba63da67355698a",
        "url": "https://huggingface.co/nesaorg/4xNomosUni_span_multijpg_fp32_opset17/resolve/main/4xNomosUni_span_multijpg_fp32_opset17.onnx",
    },
    # Misma topología SPAN ×4; preentrenado MSSIM (perfil “rápido” en retos ESR). No es el grafo reducido del informe NTIRE 2025.
    {
        "model_name": "SPANFx4Mssim",
        "local_path": f"{models_dir}/sr_extra/SPANF_x4_mssim_pretrain_fp32.onnx",
        "hash": "a9587d9645728f4710bdbe04c121f8d20ba4c9bcb9a36c6c1d7914a56fb31b01",
        "url": "https://huggingface.co/nesaorg/4xmssim_span_pretrain_fp32_opset17/resolve/main/4xmssim_span_pretrain_fp32_opset17.onnx",
    },
    # TensorStack/RIFE ONNX: inputs img0, img1 [1,3,H,W] float32, timestep [1] float32; output [1,3,H,W].
    {
        "model_name": "RifePreviewInterp",
        "local_path": f"{models_dir}/rife_preview_interp.onnx",
        "hash": "76e4cef9ab42fa7dd4e8f6e4aba47462051e3faa969e4bca6479784fbab0ac6f",
        "url": "https://huggingface.co/TensorStack/RIFE/resolve/main/model.onnx",
    },
    {
        "model_name": "RifePreviewInterpAlt",
        "local_path": f"{models_dir}/interp/rife_preview_interp_alt.onnx",
        "hash": "76e4cef9ab42fa7dd4e8f6e4aba47462051e3faa969e4bca6479784fbab0ac6f",
        "url": "https://huggingface.co/TensorStack/RIFE/resolve/main/model.onnx",
    },
    {
        "model_name": "DeoldifyArt",
        "local_path": f"{models_dir}/ColorizeArtistic.fp16.onnx",
        "hash": "c8ad5c54b1b333361e959fdc6591828931b731f6652055f891d6118532cad081",
        "url": f"{assets_repo}/v0.1.0/ColorizeArtistic.fp16.onnx",
    },
    {
        "model_name": "DeoldifyStable",
        "local_path": f"{models_dir}/ColorizeStable.fp16.onnx",
        "hash": "666811485bfd37b236fdef695dbf50de7d3a430b10dbf5a3001d1609de06ad88",
        "url": f"{assets_repo}/v0.1.0/ColorizeStable.fp16.onnx",
    },
    {
        "model_name": "DeoldifyVideo",
        "local_path": f"{models_dir}/ColorizeVideo.fp16.onnx",
        "hash": "4d93b3cca8aa514bdf18a0ed00b25e36de5a9cc70b7aec7e60132632f6feced3",
        "url": f"{assets_repo}/v0.1.0/ColorizeVideo.fp16.onnx",
    },
    {
        "model_name": "DDColorArt",
        "local_path": f"{models_dir}/ddcolor_artistic.onnx",
        "hash": "2f2510323e59995051eeac4f1ef8c267130eabf6187535defa55c11929b2b31c",
        "url": f"{assets_repo}/v0.1.0/ddcolor_artistic.onnx",
    },
    {
        "model_name": "DDcolor",
        "local_path": f"{models_dir}/ddcolor.onnx",
        "hash": "4e8b8a8d7c346ea7df08fc0bc985d30c67f5835cd1b81b6728f6bbe8b7658ae1",
        "url": f"{assets_repo}/v0.1.0/ddcolor.onnx",
    },
    {
        "model_name": "Occluder",
        "local_path": f"{models_dir}/occluder.onnx",
        "hash": "79f5c2edf10b83458693d122dd51488b210fb80c059c5d56347a047710d44a78",
        "url": f"{assets_repo}/v0.1.0/occluder.onnx",
    },
    {
        # InsightFace buffalo_l genderage.onnx (96x96, mean=0/std=1, out=[F,M,age/100]).
        "model_name": "GenderAge",
        "local_path": f"{models_dir}/genderage.onnx",
        "hash": "5aa5e4b1e9e7857c5a22b84962c91b206d6dac21348b83f890d39e8ef71cfa16",
        "url": "https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/genderage.onnx",
    },
    {
        "model_name": "XSeg",
        "local_path": f"{models_dir}/XSeg_model.onnx",
        "hash": "4381395dcbec1eef469fa71cfb381f00ac8aadc3e5decb4c29c36b6eb1f38ad9",
        "url": f"{assets_repo}/v0.1.0/XSeg_model.onnx",
    },
    {
        "model_name": "FaceParser",
        "local_path": f"{models_dir}/faceparser_resnet34.onnx",
        "hash": "5b805bba7b5660ab7070b5a381dcf75e5b3e04199f1e9387232a77a00095102e",
        "url": f"{assets_repo}/v0.1.0/faceparser_resnet34.onnx",
    },
    {
        # Trimap-free portrait matting used by the Hair Matting mask stage.
        "model_name": "MODNet",
        "local_path": f"{models_dir}/modnet_photographic_portrait_matting.onnx",
        "hash": "07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9",
        "url": "https://huggingface.co/gradio/Modnet/resolve/main/modnet.onnx",
    },
    {
        "model_name": "FaceParsingBiSeNet18",
        "local_path": f"{models_dir}/parsing/face_parsing_bisenet18.onnx",
        "hash": "0d9bd318e46987c3bdbfacae9e2c0f461cae1c6ac6ea6d43bbe541a91727e33f",
        "url": "https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18.onnx",
    },
    {
        "model_name": "CrossFaceSimSwap",
        "local_path": f"{models_dir}/crossface_simswap.onnx",
        "hash": "6452a261ec30cc30afdbe4a426d82c3b10a476f2df794e3494071c02574e6829",
        "url": "https://huggingface.co/facefusion/models-3.4.0/resolve/main/crossface_simswap.onnx",
    },
    {
        "model_name": "RvmPortraitMatting",
        "local_path": f"{models_dir}/matting/rvm_mobilenetv3_fp32.onnx",
        "hash": "88d4531297118f595bf2fd60f6f566aec2e559393802d1f436c380f0cbbd2828",
        "url": "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx",
    },
    {
        "model_name": "U2NetpSalientSeg",
        "local_path": f"{models_dir}/sam2/u2netp_human_seg.onnx",
        "hash": "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8",
        "url": "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx",
    },
    {
        "model_name": "RestoreFormerFP16",
        "local_path": f"{models_dir}/RestoreFormer.fp16.onnx",
        "hash": "150a5e35395012933614b3770b63b22b1c75f5d38087857969256baacfff4006",
        "url": "https://huggingface.co/netrunner-exe/Face-Upscalers-onnx/resolve/main/restoreformer.fp16.onnx",
    },
    {
        "model_name": "Yunet2023Mar",
        "local_path": f"{models_dir}/yunet_2023_mar.onnx",
        "hash": "490d79bc15c0e958d91c999c566c6a338b310ead96e0274dd004e59dd6abecb9",
        "url": "https://huggingface.co/facefusion/models-3.4.0/resolve/main/yunet_2023_mar.onnx",
    },
    {
        "model_name": "combo_relu3_3_relu3_1",
        "local_path": f"{models_dir}/vgg_combo_relu3_3_relu3_1.onnx",
        "hash": "1068ee41e3c67dcfbbeccbc93e539eb06f89bba08618951bb33e9be2c1fbc986",
        "url": "https://github.com/asdf31jsa/VisoMaster-Experimental/raw/refs/heads/ALL_Working/model_assets/vgg_combo_relu3_3_relu3_1.onnx",
    },
    {
        "model_name": "RD64ClipText",
        "local_path": f"{models_dir}/rd64-uni-refined.pth",
        "hash": "a4956f9a7978a75630b08c9d6ec075b7c51cf43b4751b686e3a011d4012ddc9d",
        "url": f"{assets_repo}/v0.1.0/rd64-uni-refined.pth",
    },
    {
        "model_name": "LivePortraitMotionExtractor",
        "local_path": f"{models_dir}/liveportrait_onnx/motion_extractor.onnx",
        "hash": "99d4b3c9dd3fd301910de9415a29560e38c0afaa702da51398281376cc36fdd3",
        "url": f"{assets_repo}/v0.1.0_lp/motion_extractor.onnx",
    },
    {
        "model_name": "LivePortraitAppearanceFeatureExtractor",
        "local_path": f"{models_dir}/liveportrait_onnx/appearance_feature_extractor.onnx",
        "hash": "dbbbb44e4bba12302d7137bdee6a0f249b45fb6dd879509fd5baa27d70c40e32",
        "url": f"{assets_repo}/v0.1.0_lp/appearance_feature_extractor.onnx",
    },
    {
        "model_name": "LivePortraitStitchingEye",
        "local_path": f"{models_dir}/liveportrait_onnx/stitching_eye.onnx",
        "hash": "251004fe4a994c57c8cd9f2c50f3d89feb289fb42e6bc3af74470a3a9fa7d83b",
        "url": f"{assets_repo}/v0.1.0_lp/stitching_eye.onnx",
    },
    {
        "model_name": "LivePortraitStitchingLip",
        "local_path": f"{models_dir}/liveportrait_onnx/stitching_lip.onnx",
        "hash": "1ca793eac4b0dc5464f1716cdaa62e595c2c2272c9971a444e39c164578dc34b",
        "url": f"{assets_repo}/v0.1.0_lp/stitching_lip.onnx",
    },
    {
        "model_name": "LivePortraitStitching",
        "local_path": f"{models_dir}/liveportrait_onnx/stitching.onnx",
        "hash": "43598e9747a19f4c55d8e1604fb7d7fa70ab22377d129cb7d1fe38c9a737cc79",
        "url": f"{assets_repo}/v0.1.0_lp/stitching.onnx",
    },
    {
        "model_name": "LivePortraitWarpingSpade",
        "local_path": f"{models_dir}/liveportrait_onnx/warping_spade.onnx",
        "hash": "d6ee9af4352b47e88e0521eba6b774c48204afddc8d91c671a5f7b8a0dfb4971",
        "url": f"{assets_repo}/v0.1.0_lp/warping_spade.onnx",
    },
    # --- PerformRecast (expression-only "Recast" mode of the Face Expression Restorer) ---
    {
        "model_name": "PerformRecastAppearanceFeatureExtractor",
        "local_path": f"{models_dir}/performrecast_onnx/appearance_feature_extractor.onnx",
        "hash": "208e4f848b430cbfa71a36dab7ec25a5b345882f846dbb27288abcfb2ae89a96",
        "url": "https://github.com/Glat0s/PerformRecast-onnx/releases/download/onnx-v1/appearance_feature_extractor.onnx",
    },
    {
        "model_name": "PerformRecastMotionExtractor",
        "local_path": f"{models_dir}/performrecast_onnx/motion_extractor.onnx",
        "hash": "b1b26c1b6d7520eb8020175050f0381c4f402ccaa6afbaebee259da4ff9dcb6c",
        "url": "https://github.com/Glat0s/PerformRecast-onnx/releases/download/onnx-v1/motion_extractor.onnx",
    },
    {
        "model_name": "PerformRecastWarpingModule",
        "local_path": f"{models_dir}/performrecast_onnx/warping_module.onnx",
        "hash": "92d8a1414a31a4117237bbfb667be02e71831a085af6697c9c3465200228a0ce",
        "url": "https://github.com/Glat0s/PerformRecast-onnx/releases/download/onnx-v1/warping_module.onnx",
    },
    {
        "model_name": "PerformRecastSpadeGenerator",
        "local_path": f"{models_dir}/performrecast_onnx/spade_generator.onnx",
        "hash": "4d8127313b1c2f6b53320b65208dafc22db260550f690cfa114dec646c7a8f5f",
        "url": "https://github.com/Glat0s/PerformRecast-onnx/releases/download/onnx-v1/spade_generator.onnx",
    },
    {
        "model_name": "RefLDMVAEEncoder",
        "local_path": f"{models_dir}/ref_ldm_vae_encoder.onnx",
        "hash": "b88d18e79bb0dc2a0d2763e4fd806d6ce7f885a6503a828ab862a7c284d456fc",
        "url": "https://github.com/Glat0s/ref-ldm-onnx/releases/download/v0.0.1/ref_ldm_vae_encoder.onnx",
    },
    {
        "model_name": "RefLDMVAEDecoder",
        "local_path": f"{models_dir}/ref_ldm_vae_decoder.onnx",
        "hash": "eca3065e6a40f4f73a0a14bc810769d07563a351964a0830ad59a481aa00b4f5",
        "url": "https://github.com/Glat0s/ref-ldm-onnx/releases/download/v0.0.1/ref_ldm_vae_decoder.onnx",
    },
    {
        "model_name": "RefLDM_UNET_EXTERNAL_KV",
        "local_path": f"{models_dir}/ref_ldm_unet_external_kv.onnx",
        "hash": "56edbea2aaf0361607645bbe0f35ce07ff8ddce80ee0ef617af305d50d251154",
        "url": "https://github.com/Glat0s/ref-ldm-onnx/releases/download/v0.0.1/ref_ldm_unet_external_kv.onnx",
    },
    {
        "model_name": "LivePortraitWarpingSpadeFix",
        "local_path": f"{models_dir}/liveportrait_onnx/warping_spade-fix.onnx",
        "hash": "a6164debbf1e851c3dcefa622111c42a78afd9bb8f1540e7d01172ddf642c3b5",
        "url": f"{assets_repo}/v0.1.0_lp/warping_spade-fix.onnx",
    },
    {
        "model_name": "RefLdm",
        "local_path": f"{models_dir}/ref-ldm_embedding/ckpts/refldm.ckpt",
        "hash": "ad953ba72b52ed32dd280232ff0070bc6cb097a71dce250318730c884e38b778",
        "url": "https://github.com/ChiWeiHsiao/ref-ldm/releases/download/1.0.0/refldm.ckpt",
    },
    {
        "model_name": "VQGAN",
        "local_path": f"{models_dir}/ref-ldm_embedding/ckpts/vqgan.ckpt",
        "hash": "7b08407b454f5328aaaf1eda35418a5a53dcc68caaf3bcf12ab88b8f21ec1a5d",
        "url": "https://github.com/ChiWeiHsiao/ref-ldm/releases/download/1.0.0/vqgan.ckpt",
    },
    {
        "model_name": "FaceReaging",
        "local_path": f"{models_dir}/face_reaging.onnx",
        "hash": "62c62598a71067cf12680c8421230556d08069d172f1dc645be2a5ebe815fb1f",
        "url": "https://github.com/VisoMasterFusion/VisoMaster-Fusion/releases/download/v1.0.0/face_reaging.onnx",
    },
    {
        "model_name": "OSDFacePromptEncoder",
        "local_path": f"{models_dir}/osdface/prompt_encoder.onnx",
        "hash": "83187cb142963151ff8abb7454e119e0a7e248e17c03c8deaa9a14bd6ba8f2a9",
        "url": f"{osdface_repo}/prompt_encoder.onnx",
    },
    {
        "model_name": "OSDFaceVAEEncoder",
        "local_path": f"{models_dir}/osdface/vae_encoder.onnx",
        "hash": "95f6d278737a864b02f99e51ac8cd00bdfb6c0b515b6d157470689fe0257dfa7",
        "url": f"{osdface_repo}/vae_encoder.onnx",
    },
    {
        "model_name": "OSDFaceUNet",
        "local_path": f"{models_dir}/osdface/unet.onnx",
        "hash": "b14bdaa36274da7f80f1a628aecbf7a9029239dad6223918432a16430e15c9e4",
        "url": f"{osdface_repo}/unet.onnx",
    },
    {
        "model_name": "OSDFaceUNetData",
        "local_path": f"{models_dir}/osdface/unet.onnx.data",
        "hash": "89a8ed18e13a5254874d567f6fc3607363af0103b249679951f167b6580bcc2c",
        "multipart_zip": {
            "member": "unet.onnx.data",
            "hash": "ced4b8a667a54f92b1ac149f8f5006c7b7eb4770d8301f82aaea34ec281b51cf",
            "parts": [
                {
                    "model_name": "OSDFaceUNetDataZip001",
                    "local_path": f"{models_dir}/osdface/unet.onnx.data.zip.001",
                    "hash": "e23d1a35c93ede05d00a78359381b5804368b7951596244a502dd92856e9eea3",
                    "url": f"{osdface_repo}/unet.onnx.data.zip.001",
                },
                {
                    "model_name": "OSDFaceUNetDataZip002",
                    "local_path": f"{models_dir}/osdface/unet.onnx.data.zip.002",
                    "hash": "7a404682246d84ed3d5f0e3ab8b24f062bc3d723c79e701bcec440473fb4b9d1",
                    "url": f"{osdface_repo}/unet.onnx.data.zip.002",
                },
            ],
        },
    },
    {
        "model_name": "OSDFaceVAEDecoder",
        "local_path": f"{models_dir}/osdface/vae_decoder.onnx",
        "hash": "d3ac89733f86e445b3d106e801860455cb5f44f289c12cc4673c0dfccff4e051",
        "url": f"{osdface_repo}/vae_decoder.onnx",
    },
    {
        "model_name": "OSDFaceScheduler",
        "local_path": f"{models_dir}/osdface/scheduler.json",
        "hash": "fa7586cae137df656b274b2fdbfb551e95bc9fe42334354007c2ba13db6fd0c7",
        "url": f"{osdface_repo}/scheduler.json",
    },
]

# Pesos opcionales (PyTorch / retalking): descarga con download_models.py si la lista no está vacía.
# Hash vacío: download_models acepta el fichero si existe y tiene tamaño > 8 bytes (ver integrity_checker).
pytorch_assets_list: list = [
    {
        "model_name": "DMDNet",
        "local_path": str(models_dir / "pytorch_weights" / "DMDNet.pth"),
        "hash": "",
        "url": "https://github.com/csxmli2016/DMDNet/releases/download/v1/DMDNet.pth",
    },
]

# MuseTalk 1.5 (+ VAE + Whisper), ~4 GB. Downloaded by default; opt out with
# ``download_models.py --skip-musetalk`` or VISOFUSION_SKIP_MUSETALK=1.
# Small configs come first so a bad URL fails before the 3.4 GB UNet.
_hf_mt = "https://huggingface.co/TMElyralab/MuseTalk/resolve/main"
_hf_vae = "https://huggingface.co/stabilityai/sd-vae-ft-mse/resolve/main"
_hf_wh = "https://huggingface.co/openai/whisper-tiny/resolve/main"
musetalk_assets_list: list = [
    {
        "model_name": "MuseTalkV15-Config",
        "local_path": str(models_dir / "musetalk" / "musetalkV15" / "musetalk.json"),
        "hash": "5b6923aee04d71692e0e9846c471e0a4ea07a4f686d39545e472bd4ba17e1b47",
        "url": f"{_hf_mt}/musetalkV15/musetalk.json",
    },
    {
        "model_name": "MuseTalk-SDVAE-Config",
        "local_path": str(models_dir / "musetalk" / "sd-vae" / "config.json"),
        "hash": "92d3dfb746fca211a2c9e019e285f8597412211728dce3c5bcf4eda0f2d62e7e",
        "url": f"{_hf_vae}/config.json",
    },
    {
        "model_name": "MuseTalk-Whisper-Config",
        "local_path": str(models_dir / "musetalk" / "whisper" / "config.json"),
        "hash": "ffdccec4f3211f4c63310f2b7098f309fe70f3952cedc5e4d11e43f5b2379b98",
        "url": f"{_hf_wh}/config.json",
    },
    {
        "model_name": "MuseTalk-Whisper-Preprocessor",
        "local_path": str(
            models_dir / "musetalk" / "whisper" / "preprocessor_config.json"
        ),
        "hash": "9b5cd03a36fbb8a627c64d98a5b5b126ead95a77720723944487311f0110b666",
        "url": f"{_hf_wh}/preprocessor_config.json",
    },
    {
        "model_name": "MuseTalk-Whisper-Weights",
        "local_path": str(models_dir / "musetalk" / "whisper" / "pytorch_model.bin"),
        "hash": "9607f98a2b22d9e229ae43c52ecea79dcede9e0c5cfae67e8da6eda86d8aac1d",
        "url": f"{_hf_wh}/pytorch_model.bin",
    },
    {
        "model_name": "MuseTalk-SDVAE-Weights",
        "local_path": str(
            models_dir / "musetalk" / "sd-vae" / "diffusion_pytorch_model.bin"
        ),
        "hash": "1b4889b6b1d4ce7ae320a02dedaeff1780ad77d415ea0d744b476155c6377ddc",
        "url": f"{_hf_vae}/diffusion_pytorch_model.bin",
    },
    {
        "model_name": "MuseTalkV15-UNet",
        "local_path": str(models_dir / "musetalk" / "musetalkV15" / "unet.pth"),
        "hash": "7ebf6c98c181e20838e4c0054e96e944ac60d5d692cc01db42839fe11b787007",
        "url": f"{_hf_mt}/musetalkV15/unet.pth",
    },
]
