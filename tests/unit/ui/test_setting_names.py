"""Checks that the code only uses settings that exist, and from the right place.

Settings are read by name (``control.get("SomeToggle", False)``), so a wrong name
raises nothing: the default is used and the option silently does nothing.
"""

from __future__ import annotations

import ast
import re
from functools import lru_cache
from pathlib import Path

from tests.module_stubs import QT_MODULES, stubbed_modules

_LAYOUTS = ("common", "denoiser", "face_editor", "settings", "swapper")

with stubbed_modules(
    [*QT_MODULES, "app.ui.widgets.actions.control_actions"],
    fresh=[f"app.ui.widgets.{name}_layout_data" for name in _LAYOUTS],
):
    from app.ui.widgets.common_layout_data import COMMON_LAYOUT_DATA
    from app.ui.widgets.denoiser_layout_data import DENOISER_LAYOUT_DATA
    from app.ui.widgets.face_editor_layout_data import FACE_EDITOR_LAYOUT_DATA
    from app.ui.widgets.settings_layout_data import SETTINGS_LAYOUT_DATA
    from app.ui.widgets.swapper_layout_data import SWAPPER_LAYOUT_DATA

APP = Path(__file__).resolve().parents[3] / "app"

# Every setting, and whether it is global ("control") or per face ("parameter").
WIDGETS: dict[str, dict] = {}
STORES: dict[str, str] = {}
for _layout, _tab_store in (
    (COMMON_LAYOUT_DATA, "parameter"),
    (SWAPPER_LAYOUT_DATA, "parameter"),
    (FACE_EDITOR_LAYOUT_DATA, "parameter"),
    (DENOISER_LAYOUT_DATA, "control"),
    (SETTINGS_LAYOUT_DATA, "control"),
):
    for _widgets in _layout.values():
        for _name, _widget in _widgets.items():
            if _widget.get("type") != "separator":
                WIDGETS[_name] = _widget
                STORES[_name] = _widget.get("data_type", _tab_store)

# Variables that hold the global settings, and those that hold a face's settings.
_RECEIVERS = {
    **dict.fromkeys(
        (
            "control",
            "control_global",
            "control_snapshot",
            "ctrl",
            "local_control",
            "local_control_for_worker",
            "local_control_state",
        ),
        "control",
    ),
    **dict.fromkeys(
        (
            "current_params",
            "current_widget_parameters",
            "face_params",
            "matched_params",
            "parameters",
            "parameters_for_face",
            "params",
            "params_rr",
            "sec_parameters",
            "tgt_params",
        ),
        "parameter",
    ),
}
_SETTING_SHAPE = re.compile(r"[A-Z]\w*(Toggle|Slider|Selection|Text)")
_DENOISER_PASSES = ("Before", "AfterFirst", "After")

# Look like settings but are something else: widget classes and a model.
_NOT_SETTINGS = {
    "DecimalSlider",
    "ParameterDecimalSlider",
    "ParameterSlider",
    "RD64ClipText",
}

# Written by the app itself, from another setting or from a dialog.
_APP_WRITTEN = {
    "GpuPrimaryPhysicalIndex",
    "InputFolder",
    "OutputFolder",
    "OutputMediaFolder",
    "PipelineProfileDockEnableToggle",
    "PipelineProfileOverlayEnableToggle",
    "ScreenCaptureRegionRect",
}
# (name, file): old names, read to convert or honour older workspaces.
_OLD_NAMES = {
    ("BorderBlurSlider", "processors/workers/frame_worker.py"),
    ("BorderBlurSlider", "ui/widgets/actions/save_load_actions.py"),
    ("GpuDeviceIndexSlider", "ui/widgets/actions/gpu_settings_actions.py"),
    ("SimilarityTypeSelection", "processors/video_processor.py"),
    ("SwapperResAutoSelectEnableToggle", "helpers/miscellaneous.py"),
}

# Known faults, pending. Remove each entry when it is fixed.
_UNKNOWN_PENDING = {
    # There is no eye makeup option.
    ("EyesMakeupEnableToggle", "processors/face_editors.py"),
    # They fill lists that the interface no longer has.
    ("DenoiserUNetModelSelection", "ui/main_ui.py"),
    ("ReferenceKVTensorsSelection", "ui/main_ui.py"),
    # In functions that nothing calls.
    ("DetectorTypeSelection", "ui/widgets/actions/control_actions.py"),
    ("FaceMaskTypeSelection", "ui/widgets/actions/control_actions.py"),
    ("FaceSwapperTypeSelection", "ui/main_ui.py"),
    ("FaceSwapperTypeSelection", "ui/widgets/actions/control_actions.py"),
    ("RefLDMEnableToggle", "ui/widgets/actions/control_actions.py"),
}
_WRONG_STORE_PENDING = {
    # Swap-all always takes the default swapper's recognition model.
    ("SwapModelSelection", "processors/workers/frame_worker.py"),
    # Redundant: the same settings are also read per face right after.
    ("FaceEditorEnableToggle", "processors/video_processor.py"),
    ("FaceExpressionEnableBothToggle", "processors/video_processor.py"),
    # In a function that nothing calls.
    ("FaceEditorEnableToggle", "ui/widgets/actions/control_actions.py"),
    ("FaceRestorerTypeSelection", "ui/widgets/actions/control_actions.py"),
}
# Hidden because no code uses them. Show each one again when it does something.
_HIDDEN_UNUSED = {
    "AutoMouthExcludeUpperTeethToggle",
    "AutoMouthLowerLipParserSlider",
    "AutoMouthMouthParserSlider",
    "AutoMouthRestoreModeSelection",
    "AutoMouthShowDebugOutlineToggle",
    "AutoMouthUpperLipParserSlider",
    "BackgroundBlurParserSlider",
    "BackgroundParserSlider",
    "FaceEditorBlurAmountSlider",
}


def _receiver_store(node: ast.expr) -> str | None:
    """Store read by ``node``: ``x.control``, ``s["parameters"]``, ``control or {}``."""
    if isinstance(node, ast.BoolOp):
        return _receiver_store(node.values[0])
    name: object = None
    if isinstance(node, ast.Name):
        name = node.id
    elif isinstance(node, ast.Attribute):
        name = node.attr
    elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
        name = node.slice.value
    elif (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "getattr"
        and isinstance(node.args[1], ast.Constant)
    ):
        name = node.args[1].value
    return _RECEIVERS.get(name) if isinstance(name, str) else None


def scan(source: str) -> tuple[set[str], set[tuple[str, str]]]:
    """Every string in ``source``, and the ``(name, store)`` pairs it looks up."""
    strings, lookups = set(), set()
    tree = ast.parse(source)
    in_fstrings = {
        id(part)
        for node in ast.walk(tree)
        if isinstance(node, ast.JoinedStr)
        for part in node.values
    }
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in in_fstrings
        ):
            strings.add(node.value)
        key = receiver = None
        if isinstance(node, ast.Subscript):
            key, receiver = node.slice, node.value
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("get", "pop", "setdefault")
            and node.args
        ):
            key, receiver = node.args[0], node.func.value
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            store = _receiver_store(receiver)
            if store:
                lookups.add((key.value, store))
    return strings, lookups


def unknown_names(source: str) -> set[str]:
    strings, lookups = scan(source)
    names = {text for text in strings if _SETTING_SHAPE.fullmatch(text)}
    # Settings start with a capital letter; the rest is state the app keeps there.
    names |= {name for name, _store in lookups if name[:1].isupper()}
    return {
        name
        for name in names - _NOT_SETTINGS - WIDGETS.keys()
        if not any(name + suffix in WIDGETS for suffix in _DENOISER_PASSES)
    }


def wrong_store_names(source: str) -> set[str]:
    return {name for name, store in scan(source)[1] if STORES.get(name, store) != store}


@lru_cache(maxsize=1)
def _app_sources() -> dict[str, str]:
    sources = {}
    for path in APP.rglob("*.py"):
        file = path.relative_to(APP).as_posix()
        if (
            "external/" in file
            or file.endswith("_layout_data.py")
            or file.startswith("ui/core/")
        ):
            continue
        sources[file] = path.read_text(encoding="utf-8-sig")
    return sources


def test_code_only_uses_settings_that_exist():
    found = {
        (name, file)
        for file, source in _app_sources().items()
        for name in unknown_names(source) - _APP_WRITTEN
    }
    assert found == _OLD_NAMES | _UNKNOWN_PENDING


def test_settings_are_read_from_where_they_are_stored():
    found = {
        (name, file)
        for file, source in _app_sources().items()
        for name in wrong_store_names(source)
    }
    assert found == _WRONG_STORE_PENDING


def _strings_used_by_the_app() -> set[str]:
    # The editor profiles list names only to save them.
    return set().union(
        *(
            scan(source)[0]
            for file, source in _app_sources().items()
            if not file.endswith("face_editor_profile_actions.py")
        )
    )


def test_every_visible_setting_is_used():
    strings = _strings_used_by_the_app()
    unused = {
        name
        for name, widget in WIDGETS.items()
        if name not in strings
        and not widget.get("hidden")
        and not widget.get("exec_function")
        and not name.endswith("Action")
        # Built at run time: f"DenoiserModeSelection{pass_suffix}".
        and not (name.startswith("Denoiser") and name.endswith(_DENOISER_PASSES))
    }
    assert unused == set()


def test_settings_hidden_for_doing_nothing_still_do_nothing():
    assert {n for n in _HIDDEN_UNUSED if not WIDGETS[n].get("hidden")} == set()
    assert _HIDDEN_UNUSED & _strings_used_by_the_app() == set()


def test_parents_of_settings_exist():
    missing = {
        (name, parent)
        for name, widget in WIDGETS.items()
        for key in ("parentToggle", "parentSelection")
        for parent in re.findall(r"\w+", str(widget.get(key) or ""))
        if parent not in WIDGETS
    }
    assert missing == set()


def test_scan_detects_wrong_names():
    assert unknown_names('control.get("SwapModelSelecton")') == {"SwapModelSelecton"}
    assert unknown_names('blur = edge("TopBorderBlurrSlider")') == {
        "TopBorderBlurrSlider"
    }
    assert unknown_names('parameters["SwapModelSelection"]') == set()
    assert unknown_names('control.get("swap_enabled")') == set()


def test_scan_detects_settings_read_from_the_wrong_place():
    for source in (
        'self.main_window.control.get("SwapModelSelection")',
        '(control or {}).get("SwapModelSelection")',
        'getattr(window, "control", {})["SwapModelSelection"]',
        'params["MuseTalkEnableToggle"]',  # shown per face, stored globally
    ):
        assert wrong_store_names(source), source
    assert wrong_store_names('face["parameters"]["SwapModelSelection"]') == set()
    assert wrong_store_names('control["MuseTalkEnableToggle"]') == set()


def test_defaults_are_within_the_range_of_their_slider():
    # Otherwise the slider can never go back to the default once it is moved.
    outside = {
        name: (widget["min_value"], widget["default"], widget["max_value"])
        for name, widget in WIDGETS.items()
        if name.endswith("Slider")
        and not float(widget["min_value"])
        <= float(widget["default"])
        <= float(widget["max_value"])
    }
    assert outside == {}


def test_no_setting_is_defined_twice():
    # The second definition would silently replace the first one.
    repeated = set()
    for file in (APP / "ui" / "widgets").glob("*_layout_data.py"):
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Dict):
                keys = [k.value for k in node.keys if isinstance(k, ast.Constant)]
                repeated |= {(file.name, k) for k in keys if keys.count(k) > 1}
    assert repeated == set()
