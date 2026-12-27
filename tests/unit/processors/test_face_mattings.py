import ctypes
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

# common_actions first, as the app does: control_actions alone hits an import cycle.
import app.ui.widgets.actions.common_actions  # noqa: F401
from app.helpers.hair_mask_smoother import HairMaskSmoother
from app.processors.face_mattings import HAIR_MATTING_FACEPARSER_ONLY, FaceMattings
from app.processors.models_processor import ModelsProcessor
from app.ui.widgets.actions import control_actions
from app.ui.widgets.models_toggle_data import MODELS_TOGGLE_MAP
from app.ui.widgets.swapper_layout_data import SWAPPER_LAYOUT_DATA


def setup():
    return FaceMattings(
        SimpleNamespace(
            device="cpu",
            device_type="cpu",
            binding_device_id=0,
            models={},
            model_lock=threading.RLock(),
        ),
        MagicMock(),
    )


@pytest.mark.parametrize("mode", ["Protect Target Hair", "Soften Hairline"])
@pytest.mark.parametrize("feather", [0, 6])
def test_hair_inside_opaque_coverage_and_exclusions(mode, feather):
    fm = setup()
    mask = torch.ones(1, 64, 64)
    mask[:, :4] = 0
    mask[:, 20:25, 20:25] = 0
    labels = torch.zeros(64, 64, dtype=torch.long)
    labels[5:32] = 17
    labels[40:] = 1
    fm.run_modnet = lambda _: torch.ones_like(mask)
    fm.run_hair_labels = lambda _: labels
    original = mask.clone()
    out = fm.apply_hair_matting(
        mask,
        torch.zeros(3, 64, 64),
        {
            "HairMattingModeSelection": mode,
            "HairMattingFaceDilationSlider": 0,
            "HairMattingFeatherSlider": feather,
        },
    )
    assert torch.equal(mask, original)
    assert torch.all(out <= mask)
    assert out[0, 48, 48] == 1
    if mode == "Protect Target Hair":
        assert out[0, 10, 10] < 0.05
    else:
        assert out[0, 20, 19] < 1
    assert torch.equal(out[mask == 0], mask[mask == 0])


def test_semantic_face_dilation():
    labels = torch.full((64, 64), 17)
    labels[25:40, 25:40] = 1
    matte = torch.ones(1, 64, 64)
    small = FaceMattings.compute_hair_region(matte, labels, face_dilation_px=0)
    large = FaceMattings.compute_hair_region(matte, labels, face_dilation_px=5)
    assert large.sum() < small.sum()
    assert large[0, 5, 5] == 1


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_invalid_matte_noop(bad):
    fm = setup()
    mask = torch.ones(1, 64, 64)
    fm.run_modnet = lambda _: torch.full_like(mask, bad)
    fm.run_hair_labels = MagicMock()
    assert fm.apply_hair_matting(mask, torch.zeros(3, 64, 64), {}) is mask
    fm.run_hair_labels.assert_not_called()


def test_zero_strength_skips_inference():
    fm = setup()
    fm.run_modnet = MagicMock()
    mask = torch.ones(1, 64, 64)
    assert fm.apply_hair_matting(mask, None, {"HairMattingStrengthSlider": 0}) is mask
    fm.run_modnet.assert_not_called()


def test_missing_model_and_bad_parameters_noop():
    fm = setup()
    mask = torch.ones(1, 64, 64)
    crop = torch.zeros(3, 64, 64)
    fm.models_processor.load_model = lambda _: None
    assert fm.apply_hair_matting(mask, crop, {}) is mask
    assert (
        fm.apply_hair_matting(mask, crop, {"HairMattingStrengthSlider": "bad"}) is mask
    )


def test_empty_hair_region_preserves_coverage():
    fm = setup()
    mask = torch.rand(1, 64, 64)
    fm.run_modnet = lambda _: torch.ones_like(mask)
    fm.run_hair_labels = lambda _: torch.ones(512, 512, dtype=torch.long)
    out = fm.apply_hair_matting(mask, torch.zeros(3, 128, 128), {})
    assert torch.equal(mask, out)


@pytest.mark.parametrize("dtype", [torch.float32, torch.uint8])
@pytest.mark.parametrize("size", [512, 128])
@pytest.mark.parametrize("failure", [False, True])
def test_inference_preserves_shared_source(dtype, size, failure):
    fm = setup()
    backing = torch.full((3, size, size * 2), 128, dtype=dtype)
    source = backing[:, :, ::2]
    original = backing.clone()
    session = MagicMock()
    fm.models_processor.models["MODNet"] = session

    def output(**kw):
        array = (ctypes.c_float * (512 * 512)).from_address(kw["buffer_ptr"])
        for i in range(len(array)):
            array[i] = 0.75

    session.io_binding.return_value.bind_output.side_effect = output

    def run(*_):
        if failure:
            raise RuntimeError("injected")

    fm._run_model_with_lazy_build_check = run
    result = fm.run_modnet(source)
    assert torch.equal(backing, original)
    assert (result is None) == failure
    if not failure:
        assert result.shape == (1, size, size)
        assert torch.allclose(result, torch.full_like(result, 0.75))


def test_shared_model_liveness():
    mp = ModelsProcessor.__new__(ModelsProcessor)
    mp.main_window = SimpleNamespace(
        default_parameters={},
        control={},
        parameters={
            "a": {"HairMattingEnableToggle": True},
            "b": {"HairMattingEnableToggle": False},
        },
    )
    assert mp.is_model_active_in_ui("MODNet") and mp.is_model_active_in_ui("FaceParser")
    mp.main_window.parameters["a"]["HairMattingEnableToggle"] = False
    assert not mp.is_model_active_in_ui("MODNet")
    mp.main_window.parameters["b"]["FaceParserEnableToggle"] = True
    assert mp.is_model_active_in_ui("FaceParser")
    mp.main_window.parameters["a"]["HairMattingEnableToggle"] = True
    assert mp.is_model_active_in_ui("MODNet")


def test_faceparser_only_keeps_all_parsed_hair_without_modnet():
    fm = setup()
    fm.run_modnet = MagicMock()
    labels = torch.zeros(64, 64, dtype=torch.long)
    labels[:20] = 17
    fm.run_hair_labels = lambda _: labels
    out = fm.apply_hair_matting(
        torch.ones(1, 64, 64),
        torch.zeros(3, 64, 64),
        {
            "HairMattingSourceSelection": "FaceParser only",
            "HairMattingThresholdSlider": 100,
            "HairMattingFaceDilationSlider": 0,
            "HairMattingFeatherSlider": 0,
        },
    )
    fm.run_modnet.assert_not_called()
    assert torch.all(out[0, :20] == 0) and torch.all(out[0, 20:] == 1)


def test_faceparser_only_releases_modnet_unless_another_face_uses_it():
    mp = ModelsProcessor.__new__(ModelsProcessor)
    only = {
        "HairMattingEnableToggle": True,
        "HairMattingSourceSelection": "FaceParser only",
    }
    mp.main_window = SimpleNamespace(
        default_parameters={}, control={}, parameters={"a": only}
    )
    mp.unload_model = MagicMock()
    window = SimpleNamespace(models_processor=mp)
    change = (window, "FaceParser only", "HairMattingSourceSelection")

    control_actions.handle_hair_matting_state_change(*change)
    mp.unload_model.assert_called_once_with("MODNet")

    mp.unload_model.reset_mock()
    mp.main_window.parameters["b"] = {"HairMattingEnableToggle": True}
    control_actions.handle_hair_matting_state_change(*change)
    mp.unload_model.assert_not_called()


def test_hair_detection_option_matches_the_code():
    group = SWAPPER_LAYOUT_DATA["Hair Matting (MODNet)"]
    source = group["HairMattingSourceSelection"]
    assert HAIR_MATTING_FACEPARSER_ONLY in source["options"]
    assert source["default"] != HAIR_MATTING_FACEPARSER_ONLY
    assert MODELS_TOGGLE_MAP["MODNet"][0].unless == (
        "HairMattingSourceSelection",
        HAIR_MATTING_FACEPARSER_ONLY,
    )
    threshold = group["HairMattingThresholdSlider"]
    assert threshold["requiredSelectionValue"] == source["default"]


def test_clear_reload_tracking():
    fm = setup()
    fm.models_processor.load_model = lambda _: MagicMock()
    fm.models_processor.unload_model = MagicMock()
    fm._run_model_with_lazy_build_check = MagicMock(
        side_effect=RuntimeError("injected")
    )
    fm.run_modnet(torch.zeros(3, 512, 512))
    assert fm.active_models == {"MODNet"}
    fm.unload_models()
    assert not fm.active_models
    fm.run_modnet(torch.zeros(3, 512, 512))
    assert fm.active_models == {"MODNet"}


SMOOTH_PARAMETERS = {
    "HairMattingEnableToggle": True,
    "HairMattingSourceSelection": HAIR_MATTING_FACEPARSER_ONLY,
    "HairMattingTemporalSmoothToggle": True,
}


def _published(fm, smoother, number, labels, parameters):
    fm.run_hair_labels = lambda _: labels
    smoother.submit(number)
    return fm.publish_hair_mask(
        smoother,
        smoother.begin(number),
        torch.zeros(3, 512, 512, dtype=torch.uint8),
        parameters,
        np.array([[200, 200], [300, 200], [250, 250], [210, 320], [290, 320]]),
    )


def test_hair_smoothing_only_changes_frames_with_history():
    fm, smoother = setup(), HairMaskSmoother()
    crop, swap_mask = torch.zeros(3, 512, 512), torch.ones(1, 512, 512)
    hair = torch.full((512, 512), 17)
    first = _published(fm, smoother, 0, hair, SMOOTH_PARAMETERS)
    out = fm.apply_hair_matting(swap_mask, crop, SMOOTH_PARAMETERS, smoother, first)
    assert torch.equal(out, fm.apply_hair_matting(swap_mask, crop, SMOOTH_PARAMETERS))
    # FaceParser loses the hair for a frame: part of the protection stays.
    second = _published(fm, smoother, 1, hair * 0, SMOOTH_PARAMETERS)
    fm.run_hair_labels = MagicMock()
    out = fm.apply_hair_matting(swap_mask, crop, SMOOTH_PARAMETERS, smoother, second)
    assert out.shape == swap_mask.shape
    assert out.mean() == pytest.approx(0.35, abs=0.01)
    fm.run_hair_labels.assert_not_called()  # parsed once per face


@pytest.mark.parametrize(
    "change",
    [
        {"HairMattingTemporalSmoothToggle": False},
        {"HairMattingEnableToggle": False},
        {"HairMattingSourceSelection": "FaceParser + MODNet"},
        {"HairMattingStrengthSlider": 0},
        {"HairMattingStrengthSlider": "bad"},
    ],
)
def test_hair_smoothing_needs_its_option_and_faceparser_only(change):
    fm = setup()
    labels = torch.full((512, 512), 17)
    parameters = {**SMOOTH_PARAMETERS, **change}
    assert _published(fm, HairMaskSmoother(), 0, labels, parameters) is None
