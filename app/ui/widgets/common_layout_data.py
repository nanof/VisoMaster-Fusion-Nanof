from typing import Any
import app.ui.widgets.actions.control_actions as control_actions

COMMON_LAYOUT_DATA: Any = {
    "Face Restorer": {
        "FaceRestorerEnableToggle": {
            "level": 1,
            "label": "Enable Face Restorer",
            "default": False,
            "help": "Enable the use of a face restoration model to improve the quality of the face after swapping.",
            "exec_function": control_actions.handle_restorer_state_change,
            "exec_function_args": ["FaceRestorerEnableToggle"],
        },
        "FaceRestorerTypeSelection": {
            "level": 2,
            "label": "Restorer Type",
            "options": [
                "GFPGAN-v1.4",
                "GFPGAN-1024",
                "CodeFormer",
                "GPEN-256",
                "GPEN-512",
                "GPEN-1024",
                "GPEN-2048",
                "RestoreFormer++",
                "VQFR-v2",
                "OSDFace",
            ],
            "default": "GFPGAN-v1.4",
            "parentToggle": "FaceRestorerEnableToggle",
            "requiredToggleValue": True,
            "help": "Select the model type for face restoration.",
            "exec_function": control_actions.handle_model_selection_change,
            "exec_function_args": ["FaceRestorerTypeSelection"],
        },
        "FaceRestorerDetTypeSelection": {
            "level": 2,
            "label": "Alignment",
            "options": ["Original", "Blend", "Reference"],
            "default": "Original",
            "parentToggle": "FaceRestorerEnableToggle",
            "requiredToggleValue": True,
            "help": "Select the alignment method for restoring the face to its original or blended position.",
        },
        "FaceFidelityWeightDecimalSlider": {
            "level": 2,
            "label": "Fidelity Weight",
            "min_value": "0.0",
            "max_value": "1.0",
            "default": "0.9",
            "decimals": 1,
            "step": 0.1,
            "parentToggle": "FaceRestorerEnableToggle",
            "requiredToggleValue": True,
            "help": "Adjust the fidelity weight to control how closely the restoration preserves the original face details (For CodeFormer and VQFR-v2 only).",
        },
        "OSDFaceTimestepSlider": {
            "level": 2,
            "label": "OSDFace Timestep",
            "min_value": "0",
            "max_value": "999",
            "default": "399",
            "step": 1,
            "parentToggle": "FaceRestorerEnableToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceRestorerTypeSelection",
            "requiredSelectionValue": "OSDFace",
            "help": "One-step diffusion timestep. 399 is the paper default. "
            "Lower keeps more of the swapped face; higher hallucinates more skin and teeth.",
        },
        "OSDFaceLatentStrengthDecimalSlider": {
            "level": 2,
            "label": "OSDFace Latent Strength",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "1.00",
            "decimals": 2,
            "step": 0.05,
            "parentToggle": "FaceRestorerEnableToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceRestorerTypeSelection",
            "requiredSelectionValue": "OSDFace",
            "help": "How hard OSDFace overwrites identity. 1.00 is full restoration; "
            "0.75–0.90 keeps more of the swapped face (this is OSDFace's fidelity control).",
        },
        "FaceRestorerBlendSlider": {
            "level": 2,
            "label": "Blend",
            "min_value": "0",
            "max_value": "100",
            "default": "100",
            "step": 1,
            "parentToggle": "FaceRestorerEnableToggle",
            "requiredToggleValue": True,
            "help": "Control the blend ratio between the restored face and the swapped face.",
        },
        "FaceRestorerAutoEnableToggle": {
            "level": 2,
            "label": "Auto Restore",
            "default": False,
            "parentToggle": "FaceRestorerEnableToggle",
            "requiredToggleValue": True,
            "help": "Auto Adjust Restorer Blend Amount",
        },
        "FaceRestorerAutoSharpAdjustSlider": {
            "level": 3,
            "label": "Adjust Sharpness",
            "min_value": "-60",
            "max_value": "60",
            "default": "0",
            "step": 1,
            "parentToggle": "FaceRestorerEnableToggle & FaceRestorerAutoEnableToggle",
            "requiredToggleValue": True,
            "help": "Adjust sharp calc. mostly needed for over 0, which makes the swap sharper. depends on swap model, restorer model, resolution, face size,...",
        },
        "FaceRestorerAutoMaskEnableToggle": {
            "level": 3,
            "label": "Sharpness Mask",
            "default": False,
            "parentToggle": "FaceRestorerEnableToggle & FaceRestorerAutoEnableToggle",
            "requiredToggleValue": True,
            "help": "Auto Adjust Restorer Blend Amount with sharpness Map",
        },
        "FaceRestorerAutoSharpMaskAdjustDecimalSlider": {
            "level": 4,
            "label": "Mask Adjust",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "1.00",
            "decimals": 2,
            "step": 0.05,
            "parentToggle": "FaceRestorerEnableToggle & FaceRestorerAutoEnableToggle & FaceRestorerAutoMaskEnableToggle",
            "requiredToggleValue": True,
            "help": "Adjust Min/Max Blend value change from base auto Blend value",
        },
        "FaceRestorerSubsampleEnableToggle": {
            "level": 2,
            "label": "Subsample heavy restorer (FPS mode)",
            "default": False,
            "parentToggle": "FaceRestorerEnableToggle",
            "requiredToggleValue": True,
            "help": "PERF-009: run the primary Face Restorer network only every N frames per track; "
            "in between, reuse a stable improvement map (restoredâˆ’input) applied to the current swap. "
            "Improves FPS when restoration dominates; fast mouth/eyes motion may look softer until the next full pass. "
            "Single-frame preview always runs full quality. Disables multi-face ORT batch restore for this session path. "
            "State is keyed per target face (worker parameter bucket) or stable UI object (VR / input-rotate). "
            "OSDFace always runs every frame (subsample would flicker). "
            "Set VISIOMASTER_DISABLE_RESTORER_SUBSAMPLE=1 to force full inference every frame.",
        },
        "FaceRestorerSubsampleIntervalSlider": {
            "level": 3,
            "label": "Full restorer every N frames",
            "min_value": "2",
            "max_value": "5",
            "default": "3",
            "step": 1,
            "parentToggle": "FaceRestorerEnableToggle & FaceRestorerSubsampleEnableToggle",
            "requiredToggleValue": True,
            "help": "Lower N = more full passes (better quality, less FPS gain).",
        },
        "FaceRestorerSubsampleMotionDecimalSlider": {
            "level": 3,
            "label": "Motion refresh (mean |Î”|/255, 0=off)",
            "min_value": "0.00",
            "max_value": "0.35",
            "default": "0.08",
            "decimals": 2,
            "step": 0.01,
            "parentToggle": "FaceRestorerEnableToggle & FaceRestorerSubsampleEnableToggle",
            "requiredToggleValue": True,
            "help": "If the pre-restorer swap differs from the last full pass by more than this (mean absolute RGB / 255), "
            "run a full restorer immediately. 0 disables this refresh (interval only).",
        },
        "FaceRestorerSkipSmallFaceToggle": {
            "level": 2,
            "label": "Skip restorer on small target face",
            "default": False,
            "parentToggle": "FaceRestorerEnableToggle",
            "requiredToggleValue": True,
            "help": "When ON, skips Face Restorer 1 and 2 for this face if the alignment scale is at or above the threshold "
            "(small face in frame â€” same idea as Inswapper auto-res: higher scale means more zoom). Saves GPU; applies to both restorer slots.",
        },
        "FaceRestorerSmallFaceScaleGeDecimalSlider": {
            "level": 2,
            "label": "Small-face scale threshold (â‰¥ skip)",
            "min_value": "1.00",
            "max_value": "4.00",
            "default": "2.00",
            "decimals": 2,
            "step": 0.05,
            "parentToggle": "FaceRestorerEnableToggle & FaceRestorerSkipSmallFaceToggle",
            "requiredToggleValue": True,
            "help": "Skip restoration when similarity-transform scale â‰¥ this value. Default 2.0 matches the boundary where Inswapper auto-res switches past 256 px.",
        },
        "FaceRestorerUltraLightOnnxToggle": {
            "level": 1,
            "label": "Auto ultra-light GPEN path",
            "default": False,
            "help": "When ON, temporarily use GPEN-256 Fast (128→256) instead of the selected restorer on webcam/screen and/or small target faces (see sub-toggles). "
            "Same ONNX as GPEN-256 but a 128px bottleneck before the 256 input — softer / faster preprocessing; ONNX cost is still 256×256. "
            "Skip-restorer-on-small-face (if ON) still wins and skips inference entirely. Applies to Restorer 1 and 2 when either slot runs. "
            "OSDFace is never replaced.",
        },
        "FaceRestorerUltraLightOnLiveToggle": {
            "level": 2,
            "label": "Ultra-light on webcam / screen capture",
            "default": True,
            "parentToggle": "FaceRestorerUltraLightOnnxToggle",
            "requiredToggleValue": True,
            "help": "Use the fast GPEN path while the input is live (webcam or screen).",
        },
        "FaceRestorerUltraLightOnSmallFaceToggle": {
            "level": 2,
            "label": "Ultra-light on small target face",
            "default": False,
            "parentToggle": "FaceRestorerUltraLightOnnxToggle",
            "requiredToggleValue": True,
            "help": "Use the fast GPEN path when alignment scale â‰¥ threshold (same meaning as small-face skip: higher scale = smaller face in frame).",
        },
        "FaceRestorerUltraLightScaleGeDecimalSlider": {
            "level": 3,
            "label": "Ultra-light small-face scale (â‰¥)",
            "min_value": "1.00",
            "max_value": "4.00",
            "default": "2.00",
            "decimals": 2,
            "step": 0.05,
            "parentToggle": "FaceRestorerUltraLightOnnxToggle & FaceRestorerUltraLightOnSmallFaceToggle",
            "requiredToggleValue": True,
            "help": "Trigger ultra-light GPEN when similarity-transform scale â‰¥ this value.",
        },
        "FaceRestorerUltraLightPreferFp16Toggle": {
            "level": 2,
            "label": "Ultra-light prefers FP16 GPEN",
            "default": True,
            "parentToggle": "FaceRestorerUltraLightOnnxToggle",
            "requiredToggleValue": True,
            "help": "When the auto ultra-light path activates, use GPEN-BFR-256 FP16 (HF) if available; otherwise the FP32 GPEN-BFR-256 file.",
        },
        "FaceRestorerAutoEnableToggle": {
            "level": 2,
            "label": "Auto Restore",
            "default": False,
            "parentToggle": "FaceRestorerEnableToggle",
            "requiredToggleValue": True,
            "help": "Auto Adjust Restorer Blend Amount",
        },
        "FaceRestorerAutoSharpAdjustSlider": {
            "level": 3,
            "label": "Adjust Sharpness",
            "min_value": "-60",
            "max_value": "60",
            "default": "0",
            "step": 1,
            "parentToggle": "FaceRestorerEnableToggle & FaceRestorerAutoEnableToggle",
            "requiredToggleValue": True,
            "help": "Adjust sharp calc. mostly needed for over 0, which makes the swap sharper. depends on swap model, restorer model, resolution, face size,...",
        },
        "FaceRestorerAutoMaskEnableToggle": {
            "level": 3,
            "label": "Sharpness Mask",
            "default": False,
            "parentToggle": "FaceRestorerEnableToggle & FaceRestorerAutoEnableToggle",
            "requiredToggleValue": True,
            "help": "Auto Adjust Restorer Blend Amount with sharpness Map",
        },
        "FaceRestorerAutoSharpMaskAdjustDecimalSlider": {
            "level": 4,
            "label": "Mask Adjust",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "1.00",
            "decimals": 2,
            "step": 0.05,
            "parentToggle": "FaceRestorerEnableToggle & FaceRestorerAutoEnableToggle & FaceRestorerAutoMaskEnableToggle",
            "requiredToggleValue": True,
            "help": "Adjust Min/Max Blend value change from base auto Blend value",
        },
        "FaceRestorerEnable2Toggle": {
            "level": 1,
            "label": "Enable Face Restorer 2",
            "default": False,
            "help": "Enable the use of a face restoration model to improve the quality of the face after swapping.",
            "exec_function": control_actions.handle_restorer_state_change,
            "exec_function_args": ["FaceRestorerEnable2Toggle"],
        },
        "FaceRestorerEnable2EndToggle": {
            "level": 2,
            "label": "Apply at End",
            "default": False,
            "parentToggle": "FaceRestorerEnable2Toggle",
            "requiredToggleValue": True,
            "help": "Apply the second restorer at end of pipeline (after Face Editor to compensate the sharpness loss, befor final-blur and jpeg/mpeg-Compression. when disabled apply directly after first restorer like originaly.",
        },
        "FaceRestorerType2Selection": {
            "level": 2,
            "label": "Restorer Type",
            "options": [
                "GFPGAN-v1.4",
                "GFPGAN-1024",
                "CodeFormer",
                "GPEN-256",
                "GPEN-512",
                "GPEN-1024",
                "GPEN-2048",
                "RestoreFormer++",
                "VQFR-v2",
                "OSDFace",
            ],
            "default": "GFPGAN-v1.4",
            "parentToggle": "FaceRestorerEnable2Toggle",
            "requiredToggleValue": True,
            "help": "Select the model type for face restoration.",
            "exec_function": control_actions.handle_model_selection_change,
            "exec_function_args": ["FaceRestorerType2Selection"],
        },
        "FaceRestorerDetType2Selection": {
            "level": 2,
            "label": "Alignment",
            "options": ["Original", "Blend", "Reference"],
            "default": "Original",
            "parentToggle": "FaceRestorerEnable2Toggle",
            "requiredToggleValue": True,
            "help": "Select the alignment method for restoring the face to its original or blended position.",
        },
        "FaceFidelityWeight2DecimalSlider": {
            "level": 2,
            "label": "Fidelity Weight",
            "min_value": "0.0",
            "max_value": "1.0",
            "default": "0.9",
            "decimals": 1,
            "step": 0.1,
            "parentToggle": "FaceRestorerEnable2Toggle",
            "requiredToggleValue": True,
            "help": "Adjust the fidelity weight to control how closely the restoration preserves the original face details.",
        },
        "OSDFaceTimestep2Slider": {
            "level": 2,
            "label": "OSDFace Timestep",
            "min_value": "0",
            "max_value": "999",
            "default": "399",
            "step": 1,
            "parentToggle": "FaceRestorerEnable2Toggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceRestorerType2Selection",
            "requiredSelectionValue": "OSDFace",
            "help": "One-step diffusion timestep. 399 is the paper default. "
            "Lower keeps more of the swapped face; higher hallucinates more skin and teeth.",
        },
        "OSDFaceLatentStrength2DecimalSlider": {
            "level": 2,
            "label": "OSDFace Latent Strength",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "1.00",
            "decimals": 2,
            "step": 0.05,
            "parentToggle": "FaceRestorerEnable2Toggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceRestorerType2Selection",
            "requiredSelectionValue": "OSDFace",
            "help": "How hard OSDFace overwrites identity. 1.00 is full restoration; "
            "0.75–0.90 keeps more of the swapped face (this is OSDFace's fidelity control).",
        },
        "FaceRestorerBlend2Slider": {
            "level": 2,
            "label": "Blend",
            "min_value": "0",
            "max_value": "100",
            "default": "100",
            "step": 1,
            "parentToggle": "FaceRestorerEnable2Toggle",
            "requiredToggleValue": True,
            "help": "Control the blend ratio between the restored face and the swapped face.",
        },
        "FaceRestorerAutoEnable2Toggle": {
            "level": 2,
            "label": "Auto Restore2",
            "default": False,
            "parentToggle": "FaceRestorerEnable2Toggle",
            "requiredToggleValue": True,
            "help": "Auto Adjust Restorer2 Blend Amount",
        },
        "FaceRestorerAutoSharpAdjust2Slider": {
            "level": 3,
            "label": "adjust sharpness",
            "min_value": "-60",
            "max_value": "60",
            "default": "0",
            "step": 1,
            "parentToggle": "FaceRestorerEnable2Toggle & FaceRestorerAutoEnable2Toggle",
            "requiredToggleValue": True,
            "help": "Adjust sharp calc. mostly needed for over 0, which makes the swap sharper. depends on swap model, restorer model, resolution, face size,...",
        },
        "FaceRestorerAutoMask2EnableToggle": {
            "level": 3,
            "label": "Sharpness Mask",
            "default": False,
            "parentToggle": "FaceRestorerEnable2Toggle & FaceRestorerAutoEnable2Toggle",
            "requiredToggleValue": True,
            "help": "Auto Adjust Restorer Blend Amount with sharpness Map",
        },
        "FaceRestorerAutoSharpMask2AdjustDecimalSlider": {
            "level": 4,
            "label": "Mask Adjust",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "1.00",
            "decimals": 2,
            "step": 0.05,
            "parentToggle": "FaceRestorerEnable2Toggle & FaceRestorerAutoEnable2Toggle & FaceRestorerAutoMask2EnableToggle",
            "requiredToggleValue": True,
            "help": "Adjust Min/Max Blend value change from base auto Blend value",
        },
    },
    "Face expressions": {
        "FaceExpressionBeforeTypeSelection": {
            "level": 1,
            "label": "Pipeline Position",
            "options": ["Beginning", "After First Restorer", "After Second Restorer"],
            "default": "Beginning",
            "help": "Select the Face Expression Restorer Editor position in the pipeline.",
        },
        "FaceExpressionEnableBothToggle": {
            "level": 1,
            "label": "Enable Face Expression Restorer",
            "default": False,
            "help": "Enabled the use of the LivePortrait face expression model to restore facial expressions after swapping.",
            "exec_function": control_actions.handle_face_expression_toggle_change,
            "exec_function_args": ["FaceExpressionEnableBothToggle"],
        },
        "FaceExpressionModeSelection": {
            "level": 2,
            "label": "Mode",
            "options": ["Simple", "Advanced", "Recast"],
            "default": "Simple",
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "help": "Choose 'Advanced' for fine-tuning and retargeting options. "
            "'Recast' uses the PerformRecast model for expression-only transfer.",
        },
        "FaceExpressionCropScaleBothDecimalSlider": {
            "level": 2,
            "label": "Crop Scale",
            "min_value": "1.7",
            "max_value": "3.0",
            "default": "2.3",
            "step": 0.1,
            "decimals": 1,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "help": "Changes swap crop scale. Increase the value to capture the face more distantly.",
        },
        "FaceExpressionVYRatioBothDecimalSlider": {
            "level": 2,
            "label": "VY Ratio",
            "min_value": "-0.125",
            "max_value": "-0.100",
            "default": "-0.125",
            "step": 0.001,
            "decimals": 3,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "help": "Changes the vy ratio for crop scale. Increase the value to capture the face more distantly.",
        },
        # --- RECAST MODE WIDGETS (PerformRecast model) ---
        "RecastModeSelection": {
            "level": 3,
            "label": "Recast Mode",
            "options": ["Enhancement", "Replacement", "Relative"],
            "default": "Enhancement",
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Recast",
            "help": "Enhancement adds the driving expression delta on top of the swapped "
            "face's expression (relative to the first driver frame by default). "
            "Replacement starts from the driving expression and blends back "
            "the swapped face's eye/lip/jaw identity cues. "
            "Relative aligns eye and mouth motion to the source pose while "
            "keeping structural likeness.",
        },
        "RecastRelativeStructuralBlendDecimalSlider": {
            "level": 4,
            "label": "Structural Flexibility",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "0.50",
            "decimals": 2,
            "step": 0.05,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "RecastModeSelection",
            "requiredSelectionValue": "Relative",
            "help": "Relative Mode Only: Controls how much the face structure can warp. "
            "0.0 = no expression transfer.",
        },
        "RecastDriverNeutralRefToggle": {
            "level": 3,
            "label": "Neutral Driver Reference",
            "default": True,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Recast",
            "help": "Enhancement only: use the first processed driver frame as a neutral "
            "expression reference (upstream PerformRecast default). Gestures transfer "
            "as deltas from that frame. Turn off to use the driver's absolute expression "
            "on every frame (legacy VisoMaster behavior).",
        },
        "RecastExpressionFactorDecimalSlider": {
            "level": 3,
            "label": "Expression Strength",
            "min_value": "0.0",
            "max_value": "3.0",
            "default": "1.0",
            "step": 0.1,
            "decimals": 1,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Recast",
            "help": "Strength / exaggeration of the transferred expression. 0.0 keeps "
            "the swapped face's expression, 1.0 applies the full driving expression, "
            ">1.0 exaggerates it (up to 3.0 for stylization).",
        },
        "RecastCropScaleDecimalSlider": {
            "level": 3,
            "label": "Recast Crop Scale",
            "min_value": "1.5",
            "max_value": "3.0",
            "default": "2.3",
            "step": 0.1,
            "decimals": 1,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Recast",
            "help": "Face crop framing fed to the PerformRecast models, independent of "
            "the shared 'Crop Scale' used by the Simple/Advanced (LivePortrait) modes. "
            "LOWER = tighter face = more identity detail / better similarity, but too "
            "tight for a given pose makes the generator emit a black frame (which is "
            "skipped, keeping the plain swap). RAISE it if you see black/missing faces — "
            "VR180 framing usually needs ~2.8-3.0.",
        },
        "RecastAnimationRegionSelection": {
            "level": 3,
            "label": "Animation Region",
            "options": ["all", "eyes", "lips"],
            "default": "all",
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Recast",
            "help": "Restrict the transferred expression to a facial region. The swapped "
            "face's own expression is kept outside the selected region. Index groups: "
            "eyes = keypoints 31-38, lips/jaw = keypoints 44-46.",
        },
        "RecastBrowsDrivingWeightDecimalSlider": {
            "level": 4,
            "label": "Brows Driving Weight",
            "min_value": "0.0",
            "max_value": "2.0",
            "default": "0.50",
            "step": 0.05,
            "decimals": 2,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "RecastModeSelection",
            "requiredSelectionValue": "Relative",
            "help": "Relative mode only. How strongly the driver moves the brows. "
            "0.50 matches Structural Flexibility, so the previous result is unchanged "
            "until this slider moves.",
        },
        "RecastEyeDrivingWeightDecimalSlider": {
            "level": 4,
            "label": "Eye Driving Weight",
            "min_value": "0.0",
            "max_value": "1.0",
            "default": "0.7",
            "step": 0.05,
            "decimals": 2,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Recast",
            "help": "Replacement mode only: how strongly the driver overrides the swapped "
            "face's eye-channel identity. 0.0 keeps the swapped face's eyes, 1.0 fully "
            "follows the driver. Default 0.7 matches the upstream PerformRecast blend.",
        },
        "RecastLipDrivingWeightDecimalSlider": {
            "level": 4,
            "label": "Lip Driving Weight",
            "min_value": "0.0",
            "max_value": "1.0",
            "default": "0.8",
            "step": 0.05,
            "decimals": 2,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Recast",
            "help": "Replacement mode only: how strongly the driver overrides the swapped "
            "face's lip/jaw identity. 0.0 keeps the swapped face's lips, 1.0 fully follows "
            "the driver. Default 0.8 matches the upstream PerformRecast blend.",
        },
        "RecastExpressionSmoothToggle": {
            "level": 3,
            "label": "Smooth Expression",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Recast",
            "help": "Temporally smooth the driving expression with a per-face exponential "
            "moving average to reduce micro-jitter / flicker between frames.",
        },
        "RecastSmoothStrengthDecimalSlider": {
            "level": 4,
            "label": "Smooth Strength",
            "min_value": "0.0",
            "max_value": "0.95",
            "default": "0.5",
            "step": 0.05,
            "decimals": 2,
            "parentToggle": "FaceExpressionEnableBothToggle & RecastExpressionSmoothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Recast",
            "help": "Weight given to the previous frame's expression. 0.0 = no smoothing, "
            "higher = smoother but more lag.",
        },
        "RecastPasteBackFeatherDecimalSlider": {
            "level": 3,
            "label": "Paste-back Feather",
            "min_value": "0.0",
            "max_value": "0.3",
            "default": "0.0",
            "step": 0.02,
            "decimals": 2,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Recast",
            "help": "Feather the recast crop border so it blends into the surrounding "
            "swapped face instead of showing a hard crop seam. 0.0 disables it.",
        },
        # --- SIMPLE MODE WIDGETS (RESTORING OLD FUNCTIONALITY) ---
        "FaceExpressionNeutralDecimalSlider": {
            "level": 2,
            "label": "Neutral Factor",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "0.30",
            "step": 0.05,
            "decimals": 2,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Simple",
            "help": "Percentage of expression to add. Swapped Face already has some expression due to swap, adding complet expression is not recommended and slider should be lower than 1.0",
        },
        "FaceExpressionFriendlyFactorDecimalSlider": {
            "level": 3,
            "label": "Expression Factor",
            "min_value": "0.0",
            "max_value": "3.0",
            "default": "1.0",
            "decimals": 1,
            "step": 0.1,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Simple",
            "help": "Control the expression similarity between the driving face and the swapped face.",
        },
        "FaceExpressionAnimationRegionSelection": {
            "level": 3,
            "label": "Animation Region",
            "options": ["all", "eyes", "lips"],
            "default": "all",
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Simple",
            "help": "The facial region involved in the restoration process.",
        },
        "FaceExpressionNormalizeLipsEnableToggle": {
            "level": 3,
            "label": "Normalize Lips",
            "default": True,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Simple",
            "help": "Normalize the lips during the facial restoration process.",
        },
        "FaceExpressionNormalizeLipsThresholdDecimalSlider": {
            "level": 4,
            "label": "Normalize Lips Threshold",
            "min_value": "0.10",
            "max_value": "1.00",
            "default": "0.03",
            "decimals": 2,
            "step": 0.01,
            "parentToggle": "FaceExpressionNormalizeLipsEnableToggle & FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Simple",
            "help": "Threshold value for Normalize Lips.",
        },
        "FaceExpressionAdvancedPerformanceEyesLipsOnlyToggle": {
            "level": 3,
            "label": "Advanced: eyes/lips only (faster)",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": (
                "Ignores brow and general regions for this pass even if those toggles are on, "
                "reducing LivePortrait stitching work. For motion, driving+target use one batched "
                "run when the engine allows it. "
                "VISIOMASTER_LP_MOTION_NO_BATCH2=1 forces two separate motion runs; "
                "VISIOMASTER_LP_MOTION_TRT_STATIC_BATCH=1 omits TensorRT batch-2 profile (batch-1 cache only)."
            ),
        },
        # --- ADVANCED MODE WIDGETS (CURRENT LAYOUT) ---
        "FaceExpressionMicroExpressionBoostDecimalSlider": {
            "level": 3,
            "label": "Micro-Expression Boost",
            "min_value": "0.80",
            "max_value": "1.50",
            "default": "1.00",
            "decimals": 2,
            "step": 0.01,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Amplifies movements when using Relative Motion. Default is 1.00.",
        },
        "FaceExpressionEyesToggle": {
            "level": 3,
            "label": "Restore The Eyes",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Activate the eyes face expression restorer",
        },
        "FaceExpressionNeutral_EyesDecimalSlider": {
            "level": 4,
            "label": "Neutral Eyes Factor",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "0.30",
            "step": 0.05,
            "decimals": 2,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionEyesToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Percentage of expression to add. Swapped Face already has some expression due to swap, adding complet expression is not recommended and slider should be lower than 1.0",
        },
        "FaceExpressionCameraGazeToggle": {
            "level": 4,
            "label": "Camera Gaze Lock",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionEyesToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Turns the eyes to the camera instead of following the original gaze. It fades out when the eyes close or look far down, and on faces seen from the side.",
        },
        "FaceExpressionCameraGazeStrengthDecimalSlider": {
            "level": 5,
            "label": "Gaze Strength",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "0.50",
            "decimals": 2,
            "step": 0.05,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionEyesToggle & FaceExpressionCameraGazeToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "How far the eyes turn to the camera. 0.00 leaves the gaze as it is.",
        },
        "FaceExpressionCameraGazeVerticalOffsetDecimalSlider": {
            "level": 5,
            "label": "Gaze Vertical Fine-Tune",
            "min_value": "-1.00",
            "max_value": "1.00",
            "default": "0.00",
            "decimals": 2,
            "step": 0.05,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionEyesToggle & FaceExpressionCameraGazeToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Moves the locked gaze a little up (negative values) or down (positive values), for faces whose eyelid shape makes them seem to look above or below the camera.",
        },
        "FaceExpressionStableGazeEyesToggle": {
            "level": 4,
            "label": "Relative Lids + Retargeted Gaze",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionEyesToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Combines the eye motion from Relative Position with the gaze correction from Retargeting Eyes.\n\n- eyelid motion is biased toward Relative Position\n- gaze direction is biased toward Retargeting Eyes\n\nEnabling this mode also turns on Relative Position and Retargeting Eyes.",
            "exec_function": control_actions.handle_face_expression_eye_blend_toggle,
            "exec_function_args": ["FaceExpressionStableGazeEyesToggle"],
        },
        "FaceExpressionRelativeEyesToggle": {
            "level": 4,
            "label": "Relative Position",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionEyesToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Makes the animation relative to the initial pose of the source image. Can be better for a more natural look.",
            "exec_function": control_actions.handle_face_expression_eye_blend_toggle,
            "exec_function_args": ["FaceExpressionRelativeEyesToggle"],
        },
        "FaceExpressionFriendlyFactorEyesDecimalSlider": {
            "level": 4,
            "label": "Eyes Expression Factor",
            "min_value": "0.0",
            "max_value": "3.0",
            "default": "1.0",
            "decimals": 1,
            "step": 0.1,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionEyesToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Control the expression similarity between the driving face and the swapped face of the eyes.",
        },
        "FaceExpressionRetargetingEyesBothEnableToggle": {
            "level": 4,
            "label": "Retargeting Eyes",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionEyesToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Adjusting or redirecting the gaze or movement of the eyes during the facial restoration process.",
            "exec_function": control_actions.handle_face_expression_eye_blend_toggle,
            "exec_function_args": ["FaceExpressionRetargetingEyesBothEnableToggle"],
        },
        "FaceExpressionRetargetingEyesMultiplierBothDecimalSlider": {
            "level": 5,
            "label": "Eyes Multiplier",
            "min_value": "0.0",
            "max_value": "2.0",
            "default": "1.0",
            "decimals": 1,
            "step": 0.1,
            "parentToggle": "FaceExpressionRetargetingEyesBothEnableToggle & FaceExpressionEnableBothToggle & FaceExpressionEyesToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Multiplier value for Retargeting Eyes.",
        },
        "FaceExpressionRetargetingEyesBiasBothDecimalSlider": {
            "level": 5,
            "label": "Eyes Openness Bias",
            "min_value": "-0.30",
            "max_value": "0.30",
            "default": "0.00",
            "decimals": 2,
            "step": 0.01,
            "parentToggle": "FaceExpressionRetargetingEyesBothEnableToggle & FaceExpressionEnableBothToggle & FaceExpressionEyesToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Offset added to the eye openness for Retargeting Eyes. Negative values help fully close the eyes on heavy makeup or stylized faces.",
        },
        "FaceExpressionNormalizeEyesBothEnableToggle": {
            "level": 5,
            "label": "Normalize Eyes",
            "default": True,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionEyesToggle & FaceExpressionRetargetingEyesBothEnableToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Normalize the Eyes during the facial restoration process.",
        },
        "FaceExpressionNormalizeEyesThresholdBothDecimalSlider": {
            "level": 6,
            "label": "Eyes Threshold",
            "min_value": "0.10",
            "max_value": "1.00",
            "default": "0.40",
            "decimals": 2,
            "step": 0.01,
            "parentToggle": "FaceExpressionNormalizeEyesBothEnableToggle & FaceExpressionEnableBothToggle & FaceExpressionEyesToggle & FaceExpressionRetargetingEyesBothEnableToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Threshold for the eye open ratio, it will dictate at wich open/close ratio it uses the modified faceutil function.",
        },
        "FaceExpressionNormalizeEyesMaxBothDecimalSlider": {
            "level": 6,
            "label": "Max Open Ratio",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "0.45",
            "decimals": 2,
            "step": 0.01,
            "parentToggle": "FaceExpressionNormalizeEyesBothEnableToggle & FaceExpressionEnableBothToggle & FaceExpressionEyesToggle & FaceExpressionRetargetingEyesBothEnableToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Max eye open ratio that the target will have (<0.5 is best).",
        },
        "FaceExpressionBrowsToggle": {
            "level": 3,
            "label": "Restore Brows",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Activate the restoration of eyebrows.",
        },
        "FaceExpressionNeutral_BrowsDecimalSlider": {
            "level": 4,
            "label": "Neutral Brows Factor",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "0.30",
            "step": 0.05,
            "decimals": 2,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionBrowsToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Percentage of expression to add. Swapped Face already has some expression due to swap, adding complet expression is not recommended and slider should be lower than 1.0",
        },
        "FaceExpressionRelativeBrowsToggle": {
            "level": 4,
            "label": "Relative Position",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionBrowsToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Makes the animation relative to the initial pose of the source image. Reduces geometric distortions on face shape.",
        },
        "FaceExpressionFriendlyFactorBrowsDecimalSlider": {
            "level": 4,
            "label": "Brows Expression Factor",
            "min_value": "0.0",
            "max_value": "3.0",
            "default": "1.0",
            "decimals": 1,
            "step": 0.1,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionBrowsToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Control the expression intensity for eyebrows.",
        },
        "FaceExpressionLipsToggle": {
            "level": 3,
            "label": "Restore The Lips",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Activate the lips face expression restorer",
        },
        "FaceExpressionNeutral_LipsDecimalSlider": {
            "level": 4,
            "label": "Neutral Lips Factor",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "0.30",
            "step": 0.05,
            "decimals": 2,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionLipsToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Percentage of expression to add. Swapped Face already has some expression due to swap, adding complet expression is not recommended and slider should be lower than 1.0",
        },
        "FaceExpressionRelativeLipsToggle": {
            "level": 4,
            "label": "Relative Position",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionLipsToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Makes the animation relative to the initial pose of the source image. Can be better for a more natural look.",
        },
        "FaceExpressionFriendlyFactorLipsDecimalSlider": {
            "level": 4,
            "label": "Lips Expression Factor",
            "min_value": "0.0",
            "max_value": "3.0",
            "default": "1.0",
            "decimals": 1,
            "step": 0.1,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionLipsToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Control the expression similarity between the driving face and the swapped face of the lips.",
        },
        "FaceExpressionRetargetingLipsBothEnableToggle": {
            "level": 4,
            "label": "Retargeting Lips",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionLipsToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Adjusting or modifying the position, shape, or movement of the lips during the facial restoration process.",
        },
        "FaceExpressionRetargetingLipsMultiplierBothDecimalSlider": {
            "level": 5,
            "label": "Lips Multiplier",
            "min_value": "0.0",
            "max_value": "2.0",
            "default": "1.0",
            "decimals": 1,
            "step": 0.1,
            "parentToggle": "FaceExpressionRetargetingLipsBothEnableToggle & FaceExpressionEnableBothToggle & FaceExpressionLipsToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Multiplier value for Retargeting Lips.",
        },
        "FaceExpressionNormalizeLipsBothEnableToggle": {
            "level": 4,
            "label": "Normalize Lips",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionLipsToggle & FaceExpressionRelativeLipsToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "For Relative Position. Closes the mouth of the swapped face before the motion is added, so a mouth that is already open does not stay open or open too much. Neutral Lips Factor also limits this.",
        },
        "FaceExpressionNormalizeLipsThresholdBothDecimalSlider": {
            "level": 5,
            "label": "Lips Threshold",
            "min_value": "0.00",
            "max_value": "0.20",
            "default": "0.03",
            "decimals": 2,
            "step": 0.01,
            "parentToggle": "FaceExpressionNormalizeLipsBothEnableToggle & FaceExpressionEnableBothToggle & FaceExpressionLipsToggle & FaceExpressionRelativeLipsToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "How open the mouth of the swapped face must be before Normalize Lips closes it.",
        },
        "FaceExpressionGeneralToggle": {
            "level": 3,
            "label": "Restore General Face Features",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Activate the restoration of general expressions. (Comment or Uncomment face parts in frame_edits.py for more control)",
        },
        "FaceExpressionNeutral_GeneralDecimalSlider": {
            "level": 4,
            "label": "Neutral General Factor",
            "min_value": "0.00",
            "max_value": "1.00",
            "default": "0.30",
            "step": 0.05,
            "decimals": 2,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionGeneralToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Percentage of expression to add. Swapped Face already has some expression due to swap, adding complet expression is not recommended and slider should be lower than 1.0",
        },
        "FaceExpressionRelativeGeneralToggle": {
            "level": 4,
            "label": "Relative Position",
            "default": False,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionGeneralToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Makes the animation relative to the initial pose of the source image. Reduces geometric distortions on face shape.",
        },
        "FaceExpressionGeneralNoseToggle": {
            "level": 4,
            "label": "Include Nose",
            "default": True,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionGeneralToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Adds Nose Indices to the General Expression.",
        },
        "FaceExpressionGeneralJawToggle": {
            "level": 4,
            "label": "Include Jaw",
            "default": True,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionGeneralToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Adds Jaw Indices to the General Expression.",
        },
        "FaceExpressionGeneralCheekToggle": {
            "level": 4,
            "label": "Include Cheek",
            "default": True,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionGeneralToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Adds Cheek Indices to the General Expression.",
        },
        "FaceExpressionGeneralContourToggle": {
            "level": 4,
            "label": "Include Contour",
            "default": True,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionGeneralToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Adds Contour Indices to the General Expression.",
        },
        "FaceExpressionGeneralHeadToggle": {
            "level": 4,
            "label": "Include Head top",
            "default": True,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionGeneralToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Adds Head Top Indices to the General Expression.",
        },
        "FaceExpressionFriendlyFactorGeneralDecimalSlider": {
            "level": 4,
            "label": "General Expression Factor",
            "min_value": "0.0",
            "max_value": "3.0",
            "default": "1.0",
            "decimals": 1,
            "step": 0.1,
            "parentToggle": "FaceExpressionEnableBothToggle & FaceExpressionGeneralToggle",
            "requiredToggleValue": True,
            "parentSelection": "FaceExpressionModeSelection",
            "requiredSelectionValue": "Advanced",
            "help": "Control the expression intensity for General Features.",
        },
        "AutoMouthExpressionEnableToggle": {
            "level": 1,
            "label": "Enable Auto Mouth Expression",
            "default": False,
            "exec_function": control_actions.handle_auto_mouth_toggle,
            "exec_function_args": [],
            "help": (
                "Triggers lip expression or face-parser mouth masks automatically when "
                "mouth action is detected. In 'Expression Restorer' mode, takes "
                "precedence over the face expression restorer's lip settings while "
                "preserving your eye configuration. Deactivating auto mouth restores "
                "normal face expression restorer behaviour for lips."
            ),
        },
        "AutoMouthRestoreModeSelection": {
            "hidden": True,  # nothing uses it yet
            "level": 2,
            "label": "Trigger Mode",
            "options": ["Expression Restorer", "Face Parser Only"],
            "default": "Expression Restorer",
            "parentToggle": "AutoMouthExpressionEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "'Expression Restorer': overrides the face expression restorer lip "
                "settings when mouth is detected — preserves your eye/brow/general "
                "restorer settings, updates mouth position. Slower (runs LivePortrait). "
                "'Face Parser Only': applies face-parser mouth dilation masks only, "
                "no expression transfer — faster, similar to xseg mouth."
            ),
        },
        "AutoMouthOpenThresholdDecimalSlider": {
            "level": 2,
            "label": "Confidence Threshold",
            "min_value": "0.01",
            "max_value": "0.99",
            "default": "0.50",
            "decimals": 2,
            "step": 0.01,
            "parentToggle": "AutoMouthExpressionEnableToggle",
            "requiredToggleValue": True,
            "enable_refresh_frame": False,
            "help": (
                "Minimum lip-open ratio required to activate the auto-mouth feature. "
                "The ratio is vertical_gap / horizontal_span of the mouth. "
                "Typical conversational values are 0.20–0.50; "
                "above 0.60 only fires for a very wide-open mouth. "
                "Lower values are more sensitive; higher values require a larger opening."
            ),
        },
        "AutoMouthEMAAlphaDecimalSlider": {
            "level": 2,
            "label": "EMA Smoothing",
            "min_value": "0.05",
            "max_value": "1.00",
            "default": "0.40",
            "decimals": 2,
            "step": 0.01,
            "parentToggle": "AutoMouthExpressionEnableToggle",
            "requiredToggleValue": True,
            "enable_refresh_frame": False,
            "help": (
                "Exponential moving-average factor applied to the detection confidence. "
                "Lower values smooth more aggressively (slower reaction); "
                "1.0 means no smoothing (instant response)."
            ),
        },
        "AutoMouthExpressionStrengthDecimalSlider": {
            "level": 2,
            "label": "Expression Strength",
            "min_value": "0.10",
            "max_value": "1.50",
            "default": "1.00",
            "decimals": 2,
            "step": 0.01,
            "parentToggle": "AutoMouthExpressionEnableToggle",
            "requiredToggleValue": True,
            "enable_refresh_frame": False,
            "help": (
                "Base expression factor applied to lips when auto-mouth is active. "
                "Actual strength is scaled proportionally with how far above the "
                "threshold the detected confidence is (smooth ramp-in)."
            ),
        },
        "AutoMouthAnimationRegionSelection": {
            "level": 2,
            "label": "Animation Region",
            "options": ["lips", "all"],
            "default": "lips",
            "parentToggle": "AutoMouthExpressionEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Used when the face expression restorer is not already enabled. "
                "'lips' transfers only mouth motion. 'all' includes eyes too. "
                "When the restorer is active, eye settings are inherited from it automatically."
            ),
        },
        "AutoMouthNormalizeLipsToggle": {
            "level": 2,
            "label": "Normalize Lips",
            "default": True,
            "parentToggle": "AutoMouthExpressionEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Enables lip-ratio normalisation for better lip shape accuracy. "
                "In Expression Restorer mode uses lip retargeting (Advanced) or "
                "lp_retarget_lip (Simple/fallback)."
            ),
        },
        "AutoMouthExcludeUpperTeethToggle": {
            "hidden": True,  # nothing uses it yet
            "level": 2,
            "label": "Exclude Upper Teeth Area",
            "default": False,
            "parentToggle": "AutoMouthExpressionEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "When auto-mouth is active, trims the top part of the inner-mouth "
                "face-parser mask to keep swapped upper teeth visible while preserving "
                "original inner-mouth content like tongue/cavity."
            ),
        },
        "AutoMouthShowDebugOutlineToggle": {
            "hidden": True,  # nothing uses it yet
            "level": 2,
            "label": "Show Mouth Region Outline",
            "default": False,
            "parentToggle": "AutoMouthExpressionEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Draw a green outline around the mouth region on the preview frame "
                "for debugging. Only visible when Auto Mouth Expression is active."
            ),
        },
        "AutoMouthMouthParserSlider": {
            "hidden": True,  # nothing uses it yet
            "level": 2,
            "label": "Mouth Parser",
            "min_value": "0",
            "max_value": "30",
            "default": "1",
            "step": 1,
            "parentToggle": "AutoMouthExpressionEnableToggle",
            "requiredToggleValue": True,
            "enable_refresh_frame": False,
            "help": (
                "Dilation amount for the inner-mouth face-parser mask when auto-mouth "
                "is active. Overrides the Mouth slider in the Face Swap tab."
            ),
        },
        "AutoMouthUpperLipParserSlider": {
            "hidden": True,  # nothing uses it yet
            "level": 2,
            "label": "Upper Lip Parser",
            "min_value": "0",
            "max_value": "30",
            "default": "3",
            "step": 1,
            "parentToggle": "AutoMouthExpressionEnableToggle",
            "requiredToggleValue": True,
            "enable_refresh_frame": False,
            "help": (
                "Dilation amount for the upper-lip face-parser mask when auto-mouth "
                "is active. Overrides the Upper Lip slider in the Face Swap tab."
            ),
        },
        "AutoMouthLowerLipParserSlider": {
            "hidden": True,  # nothing uses it yet
            "level": 2,
            "label": "Lower Lip Parser",
            "min_value": "0",
            "max_value": "30",
            "default": "8",
            "step": 1,
            "parentToggle": "AutoMouthExpressionEnableToggle",
            "requiredToggleValue": True,
            "enable_refresh_frame": False,
            "help": (
                "Dilation amount for the lower-lip face-parser mask when auto-mouth "
                "is active. Overrides the Lower Lip slider in the Face Swap tab."
            ),
        },
    },
    "MuseTalk Lip-Sync": {
        "MuseTalkEnableToggle": {
            "level": 1,
            "label": "Enable MuseTalk Lip-Sync",
            "default": False,
            "data_type": "control",
            "help": (
                "Optional realtime lip-sync after swap (MuseTalk 1.5). "
                "Dependencies and weights are installed by the launcher "
                "(Check / Update Dependencies + Check / Update Models). "
                "Uses the video audio track or an external WAV/MP3. Safe to leave off — "
                "does not affect the ONNX swap path when disabled."
            ),
            "exec_function": control_actions.handle_musetalk_toggle_change,
            "exec_function_args": ["MuseTalkEnableToggle"],
        },
        "MuseTalkBypassToggle": {
            "level": 2,
            "label": "Bypass lip-sync (A/B comparison)",
            "default": False,
            "data_type": "control",
            "parentToggle": "MuseTalkEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Temporarily show the swapped frame without applying MuseTalk. "
                "The MuseTalk model and prepared audio stay loaded, so switching "
                "this off restores lip-sync immediately without a reload. Useful "
                "for comparing the same paused frame before and after lip-sync."
            ),
        },
        "MuseTalkPipelineOrderSelection": {
            "level": 2,
            "label": "When to lip-sync",
            "options": [
                "Before the swap",
                "After the swap",
                "Before + light after (hybrid)",
            ],
            "default": "Before the swap",
            "data_type": "control",
            "parentToggle": "MuseTalkEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Before the swap: MuseTalk only drives the mouth pose and the swapper "
                "then paints the source identity over it, so the lips keep the face's "
                "own shape and colour and the restorer and enhancers also work on the "
                "generated mouth. This is the only way to avoid MuseTalk's generic "
                "mouth, because it cannot preserve identity by itself: its input has "
                "the lower face masked out. After the swap: lip-sync has the last "
                "word, which syncs harder but normalises the mouth toward the model's "
                "own prior. Hybrid: does 'before' for identity, then a light second "
                "pass on the mouth only to bring back the sharpness the swap flattens "
                "— costs a second inference per frame. VR180 always lip-syncs each "
                "perspective crop after the swap (before stitching); Before/Hybrid "
                "do not apply there."
            ),
        },
        "MuseTalkHybridAfterStrengthSlider": {
            "level": 3,
            "label": "Hybrid re-sync amount",
            "min_value": "0",
            "max_value": "100",
            "default": "40",
            "step": 5,
            "data_type": "control",
            "parentToggle": "MuseTalkEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "In the hybrid order, how strongly the second pass re-applies the "
                "generated mouth over the swapped one. Because the pre-swap pass "
                "already set the mouth pose, both are aligned, so this only sharpens "
                "the same shape rather than ghosting a second mouth. Higher recovers "
                "more of the lip-sync crispness the swap flattened but drifts back "
                "toward MuseTalk's colour; lower keeps more of the swap's identity. "
                "Only applies with 'Before + light after (hybrid)' selected."
            ),
        },
        "MuseTalkAudioSourceSelection": {
            "level": 2,
            "label": "Audio source",
            "options": ["Video track", "External file"],
            "default": "Video track",
            "data_type": "control",
            "parentToggle": "MuseTalkEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Video track: extract audio from the loaded media. "
                "External file: use MuseTalk Audio Path below (dubbing)."
            ),
            "exec_function": control_actions.handle_musetalk_audio_change,
            "exec_function_args": ["MuseTalkAudioSourceSelection"],
        },
        "MuseTalkAudioPathText": {
            "level": 2,
            "label": "External audio path",
            "default": "",
            "width": 220,
            "data_type": "control",
            "parentToggle": "MuseTalkEnableToggle",
            "requiredToggleValue": True,
            "help": "Path to WAV/MP3/M4A when Audio source is External file. Press Enter to apply.",
            "exec_function": control_actions.handle_musetalk_audio_change,
            "exec_function_args": ["MuseTalkAudioPathText"],
        },
        "MuseTalkExtraMarginSlider": {
            "level": 2,
            "label": "Crop extra margin",
            "min_value": "0",
            "max_value": "40",
            "default": "10",
            "step": 1,
            "data_type": "control",
            "parentToggle": "MuseTalkEnableToggle",
            "requiredToggleValue": True,
            "help": "Extra pixels added below the face bbox (MuseTalk v1.5 default 10).",
        },
        "MuseTalkFaceIndexSlider": {
            "level": 2,
            "label": "Face index",
            "min_value": "0",
            "max_value": "7",
            "default": "0",
            "step": 1,
            "data_type": "control",
            "parentToggle": "MuseTalkEnableToggle",
            "requiredToggleValue": True,
            "help": "Which detected face to lip-sync when several are present.",
        },
        "MuseTalkBlendStrengthSlider": {
            "level": 2,
            "label": "Lip-sync strength",
            "min_value": "0",
            "max_value": "100",
            "default": "100",
            "step": 5,
            "data_type": "control",
            "parentToggle": "MuseTalkEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "How much of the generated mouth replaces the original, as an alpha "
                "blend. Any value below 100 mixes the original mouth back in, and "
                "because the two mouths are in different poses that shows both at once "
                "as a ghosted 'double mouth'. Ignored while 'Repaint only the mouth' "
                "is on, which is the better way to keep identity; 0 still means "
                "untouched. 100 = full lip-sync, 0 = untouched."
            ),
        },
        "MuseTalkBboxShiftSlider": {
            "level": 2,
            "label": "Mouth openness bias",
            "min_value": "-15",
            "max_value": "15",
            "default": "0",
            "step": 1,
            "data_type": "control",
            "parentToggle": "MuseTalkEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "MuseTalk's own 'bbox_shift': moves the nose-bridge point the crop is "
                "built around, in pixels of the frame. Positive (toward the mouth) "
                "lets the audio open the mouth more but looks more generic; negative "
                "(upward) keeps more of the real face and its identity at the cost of "
                "some lip motion. 0 is MuseTalk's default, and small nudges are enough "
                "— upstream's usable range is about ±9. Needs 'Frame the crop from "
                "landmarks' on, since it acts on the landmark window."
            ),
        },
        "MuseTalkRestoreMouthToggle": {
            "level": 2,
            "label": "Sharpen the mouth (restorer)",
            "default": False,
            "data_type": "control",
            "parentToggle": "MuseTalkEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "MuseTalk generates the mouth at only 256px, so it comes out soft and "
                "plastic. This runs the same face restorer the swap uses (GFPGAN / "
                "CodeFormer) over just the generated mouth to add back teeth and lip "
                "texture — the official project's recommended fix for the resolution "
                "cap. It hallucinates plausible detail rather than the true identity, "
                "but it kills the generic look. Costs extra time per frame."
            ),
        },
        "MuseTalkRestoreMouthModelSelection": {
            "level": 3,
            "label": "Mouth restorer",
            "options": [
                "GFPGAN-v1.4",
                "CodeFormer",
                "GPEN-256",
                "GPEN-512",
                "RestoreFormer++",
            ],
            "default": "GFPGAN-v1.4",
            "data_type": "control",
            "parentToggle": "MuseTalkRestoreMouthToggle",
            "requiredToggleValue": True,
            "help": (
                "Which restorer to run on the mouth. GFPGAN is a good default; "
                "CodeFormer trades fidelity for smoothness."
            ),
        },
        "MuseTalkRestoreMouthStrengthSlider": {
            "level": 3,
            "label": "Mouth sharpening",
            "min_value": "0",
            "max_value": "100",
            "default": "60",
            "step": 5,
            "data_type": "control",
            "parentToggle": "MuseTalkRestoreMouthToggle",
            "requiredToggleValue": True,
            "help": (
                "How much of the restored mouth is blended over the generated one. "
                "Lower it if the added detail looks over-sharpened or noisy."
            ),
        },
        "MuseTalkLandmarkCropToggle": {
            "level": 2,
            "label": "Frame the crop from landmarks",
            "default": True,
            "data_type": "control",
            "parentToggle": "MuseTalkEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Build the working crop the way MuseTalk's own code does: jaw to jaw "
                "horizontally, ending at the chin, centred on the nose bridge. The "
                "detector box is a different shape, so the model sees the face at a "
                "scale it was not trained on and returns a smaller, more generic "
                "mouth. Turn this off to fall back to the detector box."
            ),
        },
        "MuseTalkFastLandmarksToggle": {
            "level": 2,
            "label": "Fast landmarks (106 instead of 68)",
            "default": False,
            "data_type": "control",
            "parentToggle": "MuseTalkEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Detect the face with the 106-point model instead of the 68-point "
                "one and re-index it to the 68-point scheme MuseTalk crops with. "
                "The 106 model costs a fraction of the 68 one (measured 1.4 ms vs "
                "26 ms per face), and the crop still uses the exact nose bridge, "
                "but the jaw contour is sampled more coarsely so the window can "
                "shift by a pixel or two. Turn off for the exact 68-point crop."
            ),
            "exec_function": control_actions.handle_musetalk_fast_landmarks_change,
            "exec_function_args": ["MuseTalkFastLandmarksToggle"],
        },
        "MuseTalkFaceParsingToggle": {
            "level": 2,
            "label": "Segment the face to blend",
            "default": True,
            "data_type": "control",
            "parentToggle": "MuseTalkEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Blend using a face-parsing mask, which is what MuseTalk's own "
                "implementation does. The repaint then follows the jaw, chin and lips "
                "instead of an ellipse, which is what caused a visible edge across "
                "the mouth. Turn this off only to compare: the fallback shape is "
                "cheaper but noticeably worse."
            ),
        },
        "MuseTalkMouthOnlyToggle": {
            "level": 2,
            "label": "Repaint only the mouth",
            "default": True,
            "data_type": "control",
            "parentToggle": "MuseTalkFaceParsingToggle",
            "requiredToggleValue": True,
            "help": (
                "Paste the generated mouth only where the mouth is, over the union of "
                "the original and the generated mouth, and always fully opaque. This "
                "is what removes the ghosted 'double mouth and double chin': the jaw "
                "and chin of the swapped face are never touched, so there is nothing "
                "left to show through, and the identity that used to be lost by "
                "repainting the whole lower face is kept. With this on, 'Lip-sync "
                "strength', 'Repaint upper limit' and 'Cheek protection' no longer "
                "apply — only the padding below. Needs face segmentation on."
            ),
        },
        "MuseTalkMouthPaddingSlider": {
            "level": 3,
            "label": "Mouth region padding",
            "min_value": "0",
            "max_value": "24",
            "default": "6",
            "step": 1,
            "data_type": "control",
            "parentToggle": "MuseTalkMouthOnlyToggle",
            "requiredToggleValue": True,
            "help": (
                "How many pixels of skin around the mouth are included in the repaint. "
                "The border is feathered over roughly this distance, so a little "
                "padding hides the seam. Raise it if you can see the edge of the "
                "repaint; lower it to keep more of the original skin, at the cost of a "
                "tighter, more visible border."
            ),
        },
        "MuseTalkRepaintTopSlider": {
            "level": 2,
            "label": "Repaint upper limit",
            "min_value": "35",
            "max_value": "65",
            "default": "50",
            "step": 1,
            "data_type": "control",
            "parentToggle": "MuseTalkFaceParsingToggle",
            "requiredToggleValue": True,
            "help": (
                "Where the repaint stops, as a percentage down the working crop. The "
                "default 50 lands on the mid-nose line, which is MuseTalk's own value. "
                "Raise it to keep more of the original nose and cheeks, lower it only "
                "if the chin needs more freedom."
            ),
        },
        "MuseTalkCheekWidthSlider": {
            "level": 2,
            "label": "Cheek protection",
            "min_value": "40",
            "max_value": "140",
            "default": "90",
            "step": 5,
            "data_type": "control",
            "parentToggle": "MuseTalkFaceParsingToggle",
            "requiredToggleValue": True,
            "help": (
                "Half-width in pixels of the central column that keeps the full mask; "
                "outside it the mask is eroded so the repaint cannot creep onto ears, "
                "hair or background. MuseTalk's default is 90. Lower it if you see "
                "bleeding at the sides of the face."
            ),
        },
        "MuseTalkLipColorToggle": {
            "level": 2,
            "label": "Recover the lip colour",
            "default": True,
            "data_type": "control",
            "parentToggle": "MuseTalkFaceParsingToggle",
            "requiredToggleValue": True,
            "help": (
                "MuseTalk paints its own magenta-ish lips regardless of the face "
                "beneath, because it drives lip shape from audio. This pulls the lip "
                "colour back toward the swapped face's own, shifting only the "
                "chrominance over the segmented lips, so the lip-sync motion and the "
                "teeth are left exactly as generated. Needs face segmentation on."
            ),
        },
        "MuseTalkLipColorStrengthSlider": {
            "level": 3,
            "label": "Lip colour recovery",
            "min_value": "0",
            "max_value": "100",
            "default": "70",
            "step": 5,
            "data_type": "control",
            "parentToggle": "MuseTalkLipColorToggle",
            "requiredToggleValue": True,
            "help": (
                "How far the lip colour is pulled back toward the original face. 0 "
                "keeps MuseTalk's own colour, 100 matches the swapped face's lips "
                "completely. The default 70 removes most of the magenta while leaving "
                "a touch of the model's own shading."
            ),
        },
        "MuseTalkMouthWidthSlider": {
            "level": 2,
            "label": "Mouth area width",
            "min_value": "20",
            "max_value": "60",
            "default": "42",
            "step": 1,
            "data_type": "control",
            "parentToggle": "MuseTalkEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Only applies with 'Segment the face to blend' off. Half-width of the "
                "fallback ellipse, as a percentage of the crop. Narrow it to repaint "
                "the lips only and leave more of the cheeks untouched; widen it if the "
                "paste edge shows near the mouth corners."
            ),
        },
        "MuseTalkMouthHeightSlider": {
            "level": 2,
            "label": "Mouth area height",
            "min_value": "15",
            "max_value": "45",
            "default": "30",
            "step": 1,
            "data_type": "control",
            "parentToggle": "MuseTalkEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Only applies with 'Segment the face to blend' off. Half-height of the "
                "fallback ellipse, as a percentage of the crop. Reduce it to keep the "
                "chin and jawline original."
            ),
        },
        "MuseTalkMouthCentreSlider": {
            "level": 2,
            "label": "Mouth area position",
            "min_value": "50",
            "max_value": "78",
            "default": "64",
            "step": 1,
            "data_type": "control",
            "parentToggle": "MuseTalkEnableToggle",
            "requiredToggleValue": True,
            "help": (
                "Only applies with 'Segment the face to blend' off. Vertical centre of "
                "the fallback ellipse, as a percentage down the crop. Raise it if the "
                "repaint sits below the lips, lower it if it reaches the nose."
            ),
        },
    },
}
