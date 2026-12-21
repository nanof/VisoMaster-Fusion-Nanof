"""The hidden fast-detect cap folds into 'Detector internal size' on load."""

from __future__ import annotations

import pytest

from app.helpers.miscellaneous import detector_input_size_from_control
from app.ui.widgets.actions import common_actions
from app.ui.widgets.settings_layout_data import SETTINGS_LAYOUT_DATA


@pytest.mark.parametrize(
    ("size", "cap", "expected"),
    [("192", "256", "192"), ("512", "384", "384"), ("320", "320", "320")],
)
def test_enabled_cap_folds_into_detector_size_keeping_effective_side(
    size, cap, expected
):
    control = {
        "DetectorInternalSizeSelection": size,
        "PerformanceFastDetectEnableToggle": True,
        "PerformanceFastDetectCapSideSelection": cap,
    }
    before = detector_input_size_from_control(control)

    common_actions.fold_fast_detect_cap_into_detector_size(control)

    assert control["DetectorInternalSizeSelection"] == expected
    assert control["PerformanceFastDetectEnableToggle"] is False
    assert detector_input_size_from_control(control) == before


def test_disabled_cap_leaves_detector_size_alone():
    control = {
        "DetectorInternalSizeSelection": "512",
        "PerformanceFastDetectEnableToggle": False,
        "PerformanceFastDetectCapSideSelection": "256",
    }

    common_actions.fold_fast_detect_cap_into_detector_size(control)

    assert control["DetectorInternalSizeSelection"] == "512"


def test_fast_detect_rows_are_hidden():
    rows = {
        key: data
        for section in SETTINGS_LAYOUT_DATA.values()
        for key, data in section.items()
    }
    assert rows["PerformanceFastDetectEnableToggle"].get("hidden") is True
    assert rows["PerformanceFastDetectCapSideSelection"].get("hidden") is True
    assert not rows["DetectorInternalSizeSelection"].get("hidden", False)
