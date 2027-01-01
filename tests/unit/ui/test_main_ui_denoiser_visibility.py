from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.ui.main_ui import (
    DENOISER_MODE_FULL_RESTORE,
    DENOISER_MODE_FULL_RESTORE_DPM2M,
    DENOISER_MODE_SINGLE_STEP,
    DENOISER_PASS_TOGGLES,
    MainWindow,
)
from app.ui.widgets.denoiser_layout_data import DENOISER_LAYOUT_DATA


def _make_parameter_widget():
    widget = MagicMock()
    widget.row_widget = MagicMock()
    widget.label_widget = MagicMock()
    widget.reset_default_button = MagicMock()
    widget.line_edit = MagicMock()
    return widget


def test_single_step_denoiser_mode_collapses_ddim_row_wrappers():
    single_step_widget = _make_parameter_widget()
    ddim_steps_widget = _make_parameter_widget()
    cfg_scale_widget = _make_parameter_widget()
    main_window = SimpleNamespace(
        parameter_widgets={
            "DenoiserSingleStepTimestepSliderBefore": single_step_widget,
            "DenoiserDDIMStepsSliderBefore": ddim_steps_widget,
            "DenoiserCFGScaleDecimalSliderBefore": cfg_scale_widget,
        }
    )

    MainWindow.update_denoiser_controls_visibility_for_pass(
        main_window, "Before", DENOISER_MODE_SINGLE_STEP
    )

    single_step_widget.row_widget.setVisible.assert_called_once_with(True)
    ddim_steps_widget.row_widget.setVisible.assert_called_once_with(False)
    cfg_scale_widget.row_widget.setVisible.assert_called_once_with(False)


def test_full_restore_denoiser_mode_collapses_single_step_row_wrapper():
    single_step_widget = _make_parameter_widget()
    ddim_steps_widget = _make_parameter_widget()
    cfg_scale_widget = _make_parameter_widget()
    main_window = SimpleNamespace(
        parameter_widgets={
            "DenoiserSingleStepTimestepSliderAfter": single_step_widget,
            "DenoiserDDIMStepsSliderAfter": ddim_steps_widget,
            "DenoiserCFGScaleDecimalSliderAfter": cfg_scale_widget,
        }
    )

    MainWindow.update_denoiser_controls_visibility_for_pass(
        main_window, "After", DENOISER_MODE_FULL_RESTORE
    )

    single_step_widget.row_widget.setVisible.assert_called_once_with(False)
    ddim_steps_widget.row_widget.setVisible.assert_called_once_with(True)
    cfg_scale_widget.row_widget.setVisible.assert_called_once_with(True)


@pytest.mark.parametrize("pass_suffix", ["Before", "AfterFirst", "After"])
@pytest.mark.parametrize(
    "mode",
    [
        DENOISER_MODE_SINGLE_STEP,
        DENOISER_MODE_FULL_RESTORE,
        DENOISER_MODE_FULL_RESTORE_DPM2M,
    ],
)
@pytest.mark.parametrize("pass_on", [False, True])
def test_settings_show_only_while_the_pass_is_on(pass_suffix, mode, pass_on):
    toggle = MagicMock()
    toggle.isChecked.return_value = pass_on
    single_step_widget = _make_parameter_widget()
    ddim_steps_widget = _make_parameter_widget()
    cfg_scale_widget = _make_parameter_widget()
    main_window = SimpleNamespace(
        parameter_widgets={
            DENOISER_PASS_TOGGLES[pass_suffix]: toggle,
            f"DenoiserSingleStepTimestepSlider{pass_suffix}": single_step_widget,
            f"DenoiserDDIMStepsSlider{pass_suffix}": ddim_steps_widget,
            f"DenoiserCFGScaleDecimalSlider{pass_suffix}": cfg_scale_widget,
        }
    )

    MainWindow.update_denoiser_controls_visibility_for_pass(
        main_window, pass_suffix, mode
    )

    is_single_step = mode == DENOISER_MODE_SINGLE_STEP
    single_step_widget.row_widget.setVisible.assert_called_once_with(
        pass_on and is_single_step
    )
    for widget in (ddim_steps_widget, cfg_scale_widget):
        widget.row_widget.setVisible.assert_called_once_with(
            pass_on and not is_single_step
        )


def test_each_pass_uses_the_switch_of_its_layout():
    rows = {
        name: data
        for section in DENOISER_LAYOUT_DATA.values()
        for name, data in section.items()
    }
    for pass_suffix, toggle_name in DENOISER_PASS_TOGGLES.items():
        assert toggle_name in rows
        mode_row = rows[f"DenoiserModeSelection{pass_suffix}"]
        assert mode_row["parentToggle"] == toggle_name
