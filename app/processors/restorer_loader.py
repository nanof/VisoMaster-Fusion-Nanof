"""Loads the selected face restorers without holding the interface."""

import threading
import traceback
from typing import TYPE_CHECKING, Any, Dict, Optional

from PySide6 import QtCore

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow

# Time without a new choice before a load starts: going through the list with the
# wheel or the arrow keys must not load every restorer on the way.
SETTLE_SECONDS = 0.2


class RestorerLoader(QtCore.QObject):
    """One thread that loads the last choice and releases the models it replaced.

    Loading a restorer takes from one second to more than twenty, and even scheduling
    a release needs ``model_lock``, which a load in progress holds. The paused preview
    waits while ``loading`` is true, so that no frame worker starts the same load.
    """

    load_started = QtCore.Signal(str)
    # Nothing selected is waiting for a load any more.
    load_finished = QtCore.Signal()

    def __init__(self, main_window: "MainWindow") -> None:
        super().__init__(
            main_window if isinstance(main_window, QtCore.QObject) else None
        )
        self._models_processor = main_window.models_processor
        self._wake = threading.Condition()
        self._wanted: Dict[int, str] = {}
        self._to_release: set[str] = set()
        self._change = 0
        self._loading = False
        self._thread: Optional[threading.Thread] = None

    @property
    def loading(self) -> bool:
        """A selected restorer is not ready yet."""
        return self._loading

    @property
    def busy(self) -> bool:
        """The thread is at work, maybe on a restorer that is no longer selected."""
        return self._thread is not None

    def select(
        self, slot_id: int, restorer_type: str | None, replaced: str | None = None
    ) -> None:
        """Set the restorer a slot needs, and the model that it no longer uses."""
        restorers = self._models_processor.face_restorers
        with self._wake:
            if restorer_type is None:
                self._wanted.pop(slot_id, None)
            else:
                self._wanted[slot_id] = restorer_type
            if replaced:
                self._to_release.add(replaced)
            self._change += 1
            was_loading = self._loading
            self._loading = any(
                not restorers.is_restorer_ready(name) for name in self._wanted.values()
            )
            if self._thread is None and (self._loading or self._to_release):
                self._thread = threading.Thread(
                    target=self._run, name="RestorerLoader", daemon=True
                )
                self._thread.start()
            self._wake.notify_all()
            if was_loading and not self._loading:
                self.load_finished.emit()

    def cancel(self) -> None:
        """Forget the loads that have not started; the next frame loads on demand."""
        with self._wake:
            self._wanted.clear()
            self._to_release.clear()
            self._change += 1
            if self._loading:
                self._loading = False
                self.load_finished.emit()
            self._wake.notify_all()

    def _run(self) -> None:
        while True:
            with self._wake:
                while self._loading and self._wake.wait(SETTLE_SECONDS):
                    pass
                change = self._change
                wanted = list(dict.fromkeys(self._wanted.values()))
                release, self._to_release = self._to_release, set()

            try:
                self._release(release)
                for restorer_type in wanted:
                    if self._change != change:
                        break
                    if self._models_processor.face_restorers.is_restorer_ready(
                        restorer_type
                    ):
                        continue
                    self.load_started.emit(restorer_type)
                    self._models_processor.face_restorers.prepare_restorer(
                        restorer_type
                    )
            except Exception as exc:
                print(f"[ERROR] Could not load the face restorer: {exc}", flush=True)
                traceback.print_exc()

            with self._wake:
                if self._change != change:
                    continue
                # A restorer that failed is retried by the frame that needs it.
                self._thread = None
                if self._loading:
                    self._loading = False
                    self.load_finished.emit()
                return

    def _release(self, model_names: set[str]) -> None:
        restorers = self._models_processor.face_restorers
        for name in model_names:
            # The user may have gone back to it meanwhile.
            if name in (restorers.active_model_slot1, restorers.active_model_slot2):
                continue
            if not restorers.is_model_used_by_extra_slots(name):
                self._models_processor.unload_model(name)


def get_restorer_loader(main_window: Any) -> RestorerLoader:
    loader = getattr(main_window, "_restorer_loader", None)
    if loader is None:
        loader = main_window._restorer_loader = RestorerLoader(main_window)
    return loader


def is_restorer_loading(main_window: Any) -> bool:
    loader = getattr(main_window, "_restorer_loader", None)
    return isinstance(loader, RestorerLoader) and loader.loading


def is_restorer_loader_busy(main_window: Any) -> bool:
    loader = getattr(main_window, "_restorer_loader", None)
    return isinstance(loader, RestorerLoader) and loader.busy


def cancel_restorer_load(main_window: Any) -> None:
    loader = getattr(main_window, "_restorer_loader", None)
    if isinstance(loader, RestorerLoader):
        loader.cancel()
