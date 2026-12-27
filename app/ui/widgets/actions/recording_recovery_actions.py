"""Offer the recordings that were cut short when the application starts."""

import threading
from datetime import datetime
from typing import TYPE_CHECKING

from PySide6 import QtCore, QtWidgets

from app.helpers import miscellaneous as misc_helpers
from app.helpers import recording_recovery as recovery
from app.helpers.recycle_bin import recycle_path
from app.ui.widgets.actions import common_actions as common_widget_actions

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow


class _Saver(QtCore.QObject):
    """Saves recordings in the background and reports each one in the GUI thread."""

    saved = QtCore.Signal(str, bool)
    failed = QtCore.Signal(str, str)

    def __init__(self, main_window: "MainWindow"):
        super().__init__(main_window)
        self.main_window = main_window
        self.saved.connect(self._on_saved)
        self.failed.connect(self._on_failed)

    def start(self, recordings: list[recovery.InterruptedRecording]) -> None:
        # If the application is closed meanwhile, the originals are still there.
        threading.Thread(target=self._run, args=(recordings,), daemon=True).start()

    def _run(self, recordings: list[recovery.InterruptedRecording]) -> None:
        for recording in recordings:
            try:
                path, with_sound = recovery.save(recording)
                self.saved.emit(str(path), with_sound)
            except Exception as e:
                self.failed.emit(str(recording.video), str(e))

    @QtCore.Slot(str, bool)
    def _on_saved(self, path: str, with_sound: bool) -> None:
        print(f"[INFO] Interrupted recording saved: {path}")
        if with_sound:
            common_widget_actions.create_and_show_toast_message(
                self.main_window, "Recording Recovered", f"Saved video to file: {path}"
            )
        else:
            common_widget_actions.create_and_show_messagebox(
                self.main_window,
                "Recording Recovered",
                f"The sound could not be added. Saved video without sound:\n{path}",
                self.main_window,
            )

    @QtCore.Slot(str, str)
    def _on_failed(self, video: str, error: str) -> None:
        print(f"[ERROR] Interrupted recording {video} not saved: {error}")
        common_widget_actions.create_and_show_messagebox(
            self.main_window,
            "Recording Not Recovered",
            f"The interrupted recording could not be saved:\n{error}\n\n"
            "It will be offered again the next time VisoMaster starts. "
            f"Until then, it is kept here without sound:\n{video}",
            self.main_window,
        )


def _describe(
    recording: recovery.InterruptedRecording, duration: float | None
) -> tuple[str, str]:
    created = datetime.fromtimestamp(recording.created).strftime("%Y-%m-%d %H:%M")
    details = f"Video: {recording.media_path.name}\nStarted: {created}"
    if duration is None:
        return "An interrupted recording was found, but it cannot be read.", details
    minutes, seconds = divmod(round(duration), 60)
    details += (
        f"\nRecorded: {minutes} min {seconds} s"
        f"\nOutput folder: {recording.output_path.parent}"
    )
    if not recording.media_path.is_file():
        details += (
            "\n\nThe original video is not available, so it would be saved "
            "without sound."
        )
    return "A recording was interrupted. Do you want to save what was recorded?", (
        details
    )


def _ask(
    main_window: "MainWindow",
    recording: recovery.InterruptedRecording,
    duration: float | None,
) -> str:
    box = QtWidgets.QMessageBox(main_window)
    box.setWindowTitle("Interrupted Recording")
    text, details = _describe(recording, duration)
    box.setText(text)
    box.setInformativeText(details)
    roles = QtWidgets.QMessageBox.ButtonRole
    save = box.addButton("Save", roles.AcceptRole) if duration is not None else None
    discard = box.addButton("Discard", roles.DestructiveRole)
    later = box.addButton("Ask Later", roles.RejectRole)
    box.setDefaultButton(save or later)
    box.setEscapeButton(later)
    box.exec()
    clicked = box.clickedButton()
    if save is not None and clicked is save:
        return "save"
    return "discard" if clicked is discard else "later"


def _discard(recording: recovery.InterruptedRecording) -> None:
    try:
        recycle_path(recording.video)
    except Exception as e:
        print(f"[WARN] Could not move {recording.video} to the recycle bin: {e}")
        return
    recovery.remove(recording.video)


def offer_interrupted_recordings(main_window: "MainWindow") -> None:
    recordings = recovery.find_interrupted()
    if not recordings or not misc_helpers.is_ffmpeg_in_path():
        return
    to_save = []
    for recording in recordings:
        answer = _ask(main_window, recording, recovery.video_duration(recording.video))
        if answer == "save":
            to_save.append(recording)
        elif answer == "discard":
            _discard(recording)
    if to_save:
        _Saver(main_window).start(to_save)
