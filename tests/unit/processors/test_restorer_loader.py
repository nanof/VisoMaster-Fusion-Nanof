import threading
import time
from types import SimpleNamespace

import pytest

from app.processors import restorer_loader
from app.processors.restorer_loader import RestorerLoader, is_restorer_loading


class _Restorers:
    active_model_slot1 = None
    active_model_slot2 = None

    def __init__(self):
        self.ready = set()
        self.prepared = []
        self.fails = False
        self.started = threading.Event()
        self.gate = threading.Event()
        self.gate.set()

    def is_restorer_ready(self, name):
        return name in self.ready

    def is_model_used_by_extra_slots(self, name):
        return name == "InDetailer"

    def prepare_restorer(self, name):
        self.prepared.append(name)
        self.started.set()
        assert self.gate.wait(5)
        if self.fails:
            raise RuntimeError("no model")
        self.ready.add(name)


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setattr(restorer_loader, "SETTLE_SECONDS", 0.05)
    restorers = _Restorers()
    unloaded = []
    window = SimpleNamespace(
        models_processor=SimpleNamespace(
            face_restorers=restorers, unload_model=unloaded.append
        )
    )
    window._restorer_loader = RestorerLoader(window)
    return window, window._restorer_loader, restorers, unloaded


def _wait_idle(loader):
    deadline = time.monotonic() + 5
    while loader.busy:
        assert time.monotonic() < deadline
        time.sleep(0.005)


def test_select_returns_before_the_load_ends(setup):
    window, loader, restorers, _ = setup
    restorers.gate.clear()
    loader.select(1, "GFPGAN-v1.4")
    assert restorers.started.wait(5)
    assert is_restorer_loading(window)
    restorers.gate.set()
    _wait_idle(loader)
    assert not is_restorer_loading(window)
    assert restorers.prepared == ["GFPGAN-v1.4"]


def test_only_the_last_of_several_quick_choices_is_loaded(setup):
    _, loader, restorers, _ = setup
    for name in ("GPEN-256", "GPEN-512", "CodeFormer"):
        loader.select(1, name)
    _wait_idle(loader)
    assert restorers.prepared == ["CodeFormer"]


def test_going_back_to_a_ready_restorer_frees_the_preview_at_once(setup):
    window, loader, restorers, _ = setup
    restorers.ready.add("GPEN-256")
    restorers.gate.clear()
    loader.select(1, "GFPGAN-v1.4")
    assert restorers.started.wait(5)
    loader.select(1, "GPEN-256")
    assert not is_restorer_loading(window)
    assert loader.busy
    restorers.gate.set()
    _wait_idle(loader)


def test_choice_made_during_a_load_is_loaded_next(setup):
    window, loader, restorers, _ = setup
    restorers.gate.clear()
    loader.select(1, "GFPGAN-v1.4")
    assert restorers.started.wait(5)
    loader.select(1, "GPEN-512")
    assert is_restorer_loading(window)
    restorers.gate.set()
    _wait_idle(loader)
    assert restorers.prepared == ["GFPGAN-v1.4", "GPEN-512"]


def test_replaced_model_is_released_unless_something_uses_it(setup):
    _, loader, restorers, unloaded = setup
    restorers.active_model_slot2 = "InSlot2"
    for name in ("Old", "InSlot2", "InDetailer"):
        loader.select(1, None, replaced=name)
    _wait_idle(loader)
    assert unloaded == ["Old"]


def test_failed_load_does_not_hold_the_preview(setup):
    window, loader, restorers, _ = setup
    restorers.fails = True
    loader.select(1, "GPEN-512")
    _wait_idle(loader)
    assert not is_restorer_loading(window)


def test_cancel_drops_a_load_that_has_not_started(setup):
    window, loader, restorers, _ = setup
    loader.select(1, "GPEN-512")
    loader.cancel()
    assert not is_restorer_loading(window)
    _wait_idle(loader)
    assert restorers.prepared == []


def _face_restorers(monkeypatch, provider="TensorRT-Engine"):
    from app.processors import face_restorers as module

    monkeypatch.delenv("VISIOMASTER_GPEN_FORCE_ORT", raising=False)
    monkeypatch.setattr(module.torch.cuda, "is_available", lambda: True)
    loads = []
    processor = SimpleNamespace(
        device="cuda",
        provider_name=provider,
        models={},
        models_trt={},
        load_model=loads.append,
    )
    return module.FaceRestorers(processor), loads


def test_custom_gpen_never_loads_the_onnx_session(monkeypatch):
    restorers, loads = _face_restorers(monkeypatch)
    built = []
    monkeypatch.setattr(
        restorers, "_get_gpen_runner", lambda *key: built.append(key) or object()
    )
    assert not restorers.is_restorer_ready("GPEN-512")
    restorers.prepare_restorer("GPEN-512")
    restorers._gpen_output_dtype("GPENBFR512")
    assert built == [(512, "std")]
    assert loads == []
    restorers._gpen_runner[(512, "std")] = object()
    assert restorers.is_restorer_ready("GPEN-512")


def test_onnx_restorers_and_failed_kernels_use_the_session(monkeypatch):
    restorers, loads = _face_restorers(monkeypatch)
    monkeypatch.setattr(restorers, "_get_gpen_runner", lambda *key: None)
    restorers.prepare_restorer("GPEN-256")
    restorers.prepare_restorer("CodeFormer")
    assert loads == ["GPENBFR256", "CodeFormer"]
    assert not restorers.is_restorer_ready("CodeFormer")
    restorers.models_processor.models["CodeFormer"] = object()
    assert restorers.is_restorer_ready("CodeFormer")


@pytest.mark.parametrize(
    ("setting", "is_1024", "compiled"),
    [(None, True, True), ("0", True, False), ("0", False, True)],
)
def test_gfpgan_is_compiled_unless_1024_opts_out(
    monkeypatch, setting, is_1024, compiled
):
    from custom_kernels.gfpgan_v1_4 import gfpgan_torch

    if setting is None:
        monkeypatch.delenv("GFPGAN1024_TORCH_COMPILE", raising=False)
    else:
        monkeypatch.setenv("GFPGAN1024_TORCH_COMPILE", setting)
    restorers, _ = _face_restorers(monkeypatch)
    signal = SimpleNamespace(emit=lambda *_: None)
    restorers.models_processor.show_build_dialog = signal
    restorers.models_processor.hide_build_dialog = signal
    restorers.models_processor.cuda_graph_capture_lock = threading.Lock()
    restorers._gfpgan_torch = restorers._gfpgan1024_torch = object()
    asked = []
    monkeypatch.setattr(
        gfpgan_torch,
        "build_cuda_graph_runner",
        lambda model, inp_shape, torch_compile: asked.append(torch_compile) or model,
    )
    assert restorers._get_gfpgan_runner(is_1024=is_1024) is not None
    assert asked == [compiled]
