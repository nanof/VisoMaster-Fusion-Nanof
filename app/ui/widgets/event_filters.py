from typing import TYPE_CHECKING
from functools import partial

from PySide6 import QtWidgets, QtGui, QtCore
from app.ui.widgets.actions import list_view_actions
from app.ui.widgets.actions import video_control_actions
from app.ui.widgets.actions import graphics_view_actions
from app.ui.widgets import ui_workers
import app.helpers.miscellaneous as misc_helpers

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow


class GraphicsViewEventFilter(QtCore.QObject):
    def __init__(self, main_window: "MainWindow", parent=None):
        super().__init__(parent)
        self.main_window = main_window

    def eventFilter(self, graphics_object: QtWidgets.QGraphicsView, event):
        if event.type() == QtCore.QEvent.Type.Resize:
            graphics_view_actions.position_preview_overlay_labels(self.main_window)
        if event.type() == QtCore.QEvent.Type.MouseButtonPress:
            if event.button() == QtCore.Qt.MouseButton.LeftButton:
                graphics_object.setFocus(QtCore.Qt.FocusReason.MouseFocusReason)
                self.main_window.buttonMediaPlay.click()
                # You can emit a signal or call another function here
                return True  # Mark the event as handled
        return False  # Pass the event to the original handler


class videoSeekSliderLineEditEventFilter(QtCore.QObject):
    def __init__(self, main_window: "MainWindow", parent=None):
        super().__init__(parent)
        self.main_window = main_window

    def eventFilter(self, line_edit: QtWidgets.QLineEdit, event):
        if event.type() == QtCore.QEvent.KeyPress:
            # Check if the pressed key is Enter/Return
            if event.key() in (QtCore.Qt.Key_Enter, QtCore.Qt.Key_Return):
                if video_control_actions.is_issue_scan_active(self.main_window):
                    return True
                new_value = line_edit.text()
                # Reset the line edit value to the slider value if the user input an empty text
                if new_value == "":
                    new_value = str(self.main_window.videoSeekSlider.value())
                else:
                    new_value = int(new_value)
                    max_frame_number = video_control_actions.timeline_last_frame(
                        self.main_window
                    )
                    # If the value entered by user if greater than the max no of frames in the video, set the new value to the max_frame_number
                    if new_value > max_frame_number:
                        new_value = max_frame_number
                # Update values of line edit and slider
                line_edit.setText(str(new_value))
                self.main_window._resume_playback_after_seek_pending = (
                    video_control_actions.is_preview_playing(self.main_window)
                )
                self.main_window.videoSeekSlider.setValue(int(new_value))
                self.main_window.video_processor.process_current_frame()  # Process the current frame
                video_control_actions.resume_playback_after_seek_if_applicable(
                    self.main_window
                )

                return True
        return False


class VideoSeekSliderEventFilter(QtCore.QObject):
    # Restarting playback on every wheel notch would stutter; wait for a short pause.
    WHEEL_RESUME_DELAY_MS = 250

    def __init__(self, main_window: "MainWindow", parent=None):
        super().__init__(parent)
        self.main_window = main_window
        self._wheel_resume_timer = QtCore.QTimer(self)
        self._wheel_resume_timer.setSingleShot(True)
        self._wheel_resume_timer.setInterval(self.WHEEL_RESUME_DELAY_MS)
        self._wheel_resume_timer.timeout.connect(self._resume_after_wheel)

    def _resume_after_wheel(self) -> None:
        video_control_actions.resume_playback_after_seek_if_applicable(self.main_window)

    def eventFilter(self, slider, event):
        if event.type() == QtCore.QEvent.Type.Wheel:
            # Intercept mousewheel to use FrameSkipStepSlider logic
            delta = event.angleDelta().y()
            # The first notch stops playback, so later ones rely on the running timer.
            resume = delta != 0 and (
                self._wheel_resume_timer.isActive()
                or video_control_actions.is_preview_playing(self.main_window)
            )
            if delta > 0:
                # If wheel up (Advance)
                video_control_actions.advance_video_slider_by_n_frames(self.main_window)
            elif delta < 0:
                # If wheel down (Rewind)
                video_control_actions.rewind_video_slider_by_n_frames(self.main_window)
            if resume:
                self.main_window._resume_playback_after_seek_pending = True
                self._wheel_resume_timer.start()

            return True  # Stop QT from applying default values

        # Arrow keys: handled by MainWindow window-level shortcuts (±20s).
        # For other events, use the default behavior
        return super().eventFilter(slider, event)


class ListWidgetEventFilter(QtCore.QObject):
    def __init__(self, main_window: "MainWindow", parent=None):
        super().__init__(parent)
        self.main_window = main_window

    def eventFilter(
        self,
        list_widget: QtWidgets.QListWidget,
        event: QtCore.QEvent | QtGui.QDropEvent | QtGui.QMouseEvent,
    ):
        # During application shutdown, Qt deletes the C++ widgets before the
        # Python wrappers; events may still fire on this filter while the
        # underlying QListWidget / its viewport have already been destroyed.
        # Touching them then raises shiboken's "Internal C++ object … already
        # deleted." Bail out cleanly so the atexit traceback stops appearing.
        try:
            target_videos_list = self.main_window.targetVideosList
            target_videos_viewport = target_videos_list.viewport()
            input_faces_list = self.main_window.inputFacesList
            input_faces_viewport = input_faces_list.viewport()
        except RuntimeError:
            return False

        if list_widget == target_videos_list or list_widget == target_videos_viewport:
            if event.type() == QtCore.QEvent.Type.MouseButtonPress:
                if (
                    event.button() == QtCore.Qt.MouseButton.LeftButton
                    and not self.main_window.target_videos
                ):
                    list_view_actions.select_target_medias(self.main_window, "folder")

            elif event.type() == QtCore.QEvent.Type.DragEnter:
                # Accept drag events with URLs
                if event.mimeData().hasUrls():
                    urls = event.mimeData().urls()
                    print("[INFO] Drag: URLS", [url.toLocalFile() for url in urls])
                    event.acceptProposedAction()
                    return True
            # Handle the drop event
            elif event.type() == QtCore.QEvent.Type.Drop:
                if event.mimeData().hasUrls():
                    if video_control_actions.block_if_issue_scan_active(
                        self.main_window, "change target media"
                    ):
                        event.ignore()
                        return True
                    # Extract file paths
                    file_paths = []
                    for url in event.mimeData().urls():
                        url = url.toLocalFile()
                        if misc_helpers.is_image_file(
                            url
                        ) or misc_helpers.is_video_file(url):
                            file_paths.append(url)
                        else:
                            print(f"[ERROR] {url} is not an Video or Image file")
                    # print("Drop: URLS", [url.toLocalFile() for url in urls])
                    if file_paths:
                        self.main_window.video_loader_worker = (
                            ui_workers.TargetMediaLoaderWorker(
                                main_window=self.main_window,
                                folder_name=False,
                                files_list=file_paths,
                                sort_mode=list_view_actions.get_target_media_sort_mode(
                                    self.main_window
                                ),
                            )
                        )
                        self.main_window.video_loader_worker.thumbnail_ready.connect(
                            partial(
                                list_view_actions.add_media_thumbnail_to_target_videos_list,
                                self.main_window,
                            )
                        )
                        self.main_window.video_loader_worker.finished.connect(
                            partial(
                                list_view_actions.filter_target_videos,
                                self.main_window,
                            )
                        )
                        self.main_window.video_loader_worker.start()
                    event.acceptProposedAction()
                    return True

            elif event.type() == QtCore.QEvent.Type.Wheel:
                if event.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier:
                    list_view_actions.apply_wheel_zoom_to_thumbnail_list(
                        self.main_window,
                        self.main_window.targetVideosList,
                        event.angleDelta().y(),
                    )
                    return True

        elif list_widget == input_faces_list or list_widget == input_faces_viewport:
            if event.type() == QtCore.QEvent.Type.MouseButtonPress:
                if (
                    event.button() == QtCore.Qt.MouseButton.LeftButton
                    and not self.main_window.input_faces
                ):
                    list_view_actions.select_input_face_images(
                        self.main_window, "folder"
                    )

            elif event.type() == QtCore.QEvent.Type.DragEnter:
                # Accept drag events with URLs
                if event.mimeData().hasUrls():
                    urls = event.mimeData().urls()
                    print("[INFO] Drag: URLS", [url.toLocalFile() for url in urls])
                    event.acceptProposedAction()
                    return True
            # Handle the drop event
            elif event.type() == QtCore.QEvent.Type.Drop:
                if event.mimeData().hasUrls():
                    if video_control_actions.block_if_issue_scan_active(
                        self.main_window, "load input faces"
                    ):
                        event.ignore()
                        return True
                    # Extract file paths
                    file_paths = []
                    for url in event.mimeData().urls():
                        url = url.toLocalFile()
                        if misc_helpers.is_image_file(url):
                            file_paths.append(url)
                        else:
                            print(f"[ERROR] {url} is not an Image file")
                    # print("Drop: URLS", [url.toLocalFile() for url in urls])
                    if file_paths:
                        self.main_window.input_faces_loader_worker = (
                            ui_workers.InputFacesLoaderWorker(
                                main_window=self.main_window,
                                folder_name=False,
                                files_list=file_paths,
                            )
                        )
                        self.main_window.input_faces_loader_worker.thumbnail_ready.connect(
                            partial(
                                list_view_actions.add_media_thumbnail_to_source_faces_list,
                                self.main_window,
                            )
                        )
                        self.main_window.input_faces_loader_worker.start()
                    event.acceptProposedAction()
                    return True

            elif event.type() == QtCore.QEvent.Type.Wheel:
                if event.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier:
                    list_view_actions.apply_wheel_zoom_to_thumbnail_list(
                        self.main_window,
                        self.main_window.inputFacesList,
                        event.angleDelta().y(),
                    )
                    return True

        elif (
            list_widget == self.main_window.inputFacesFavoritesList
            or list_widget == self.main_window.inputFacesFavoritesList.viewport()
        ):
            if event.type() == QtCore.QEvent.Type.Wheel:
                if event.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier:
                    list_view_actions.apply_wheel_zoom_to_thumbnail_list(
                        self.main_window,
                        self.main_window.inputFacesFavoritesList,
                        event.angleDelta().y(),
                    )
                    return True

        return super().eventFilter(list_widget, event)
