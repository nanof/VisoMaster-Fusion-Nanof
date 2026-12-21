from typing import TYPE_CHECKING

from PySide6 import QtCore, QtWidgets

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow


# Upstream names on the left; this branch's generated UI keeps the older names.
_LEGACY_FILTER_CHECKBOX_NAMES = {
    "targetVideosFilterImagesCheckBox": "filterImagesCheckBox",
    "targetVideosFilterVideosCheckBox": "filterVideosCheckBox",
    "targetVideosFilterWebcamsCheckBox": "filterWebcamsCheckBox",
}


def _get_target_video_filter_checked(
    main_window: "MainWindow", action_name: str, checkbox_name: str, default: bool
) -> bool:
    for name in (checkbox_name, _LEGACY_FILTER_CHECKBOX_NAMES.get(checkbox_name)):
        checkbox = getattr(main_window, name, None) if name else None
        if checkbox is not None:
            return checkbox.isChecked()

    action = getattr(main_window, action_name, None)
    if action is not None:
        return action.isChecked()

    return default


def filter_target_videos(main_window: "MainWindow", *args):
    if getattr(main_window, "_closing", False):
        return
    worker = getattr(main_window, "target_videos_filter_worker", None)
    if worker is None or getattr(worker, "_retired", False):
        return
    worker.stop_thread()

    # Capture all Qt widget data in the main thread before starting the worker
    search_text = main_window.targetVideosSearchBox.text().lower()

    include_file_types = []
    if _get_target_video_filter_checked(
        main_window,
        "targetVideosFilterImagesAction",
        "targetVideosFilterImagesCheckBox",
        True,
    ):
        include_file_types.append("image")
    if _get_target_video_filter_checked(
        main_window,
        "targetVideosFilterVideosAction",
        "targetVideosFilterVideosCheckBox",
        True,
    ):
        include_file_types.append("video")
    if _get_target_video_filter_checked(
        main_window,
        "targetVideosFilterWebcamsAction",
        "targetVideosFilterWebcamsCheckBox",
        False,
    ):
        include_file_types.append("webcam")
    if main_window.filterScreenCaptureCheckBox.isChecked():
        include_file_types.append("screen")

    min_width = 0
    min_height = 0
    min_w_spin = getattr(main_window, "targetMediaMinWidthSpinBox", None)
    min_h_spin = getattr(main_window, "targetMediaMinHeightSpinBox", None)
    if min_w_spin is not None:
        min_width = int(min_w_spin.value())
    if min_h_spin is not None:
        min_height = int(min_h_spin.value())

    items_snapshot = []
    for i in range(main_window.targetVideosList.count()):
        item = main_window.targetVideosList.item(i)
        item_widget = main_window.targetVideosList.itemWidget(item)
        if item_widget is not None:
            metadata = getattr(item_widget, "_media_metadata", None)
            width = int(getattr(metadata, "width", 0) or 0)
            height = int(getattr(metadata, "height", 0) or 0)
            items_snapshot.append(
                (i, item_widget.media_path, item_widget.file_type, width, height)
            )

    worker.search_text = search_text
    worker.include_file_types = include_file_types
    worker.min_image_size = (min_width, min_height)
    worker.items_snapshot = items_snapshot
    worker.start()


def filter_input_faces(main_window: "MainWindow", *args):
    if getattr(main_window, "_closing", False):
        return
    worker = getattr(main_window, "input_faces_filter_worker", None)
    if worker is None or getattr(worker, "_retired", False):
        return
    worker.stop_thread()

    # Capture all Qt widget data in the main thread before starting the worker
    search_text = main_window.inputFacesSearchBox.text().lower()

    items_snapshot = []
    for i in range(main_window.inputFacesList.count()):
        item = main_window.inputFacesList.item(i)
        item_widget = main_window.inputFacesList.itemWidget(item)
        if item_widget is not None:
            items_snapshot.append((i, item_widget.media_path))

    worker = main_window.input_faces_filter_worker
    worker.search_text = search_text
    worker.items_snapshot = items_snapshot
    worker.start()


def filter_input_faces_favorites(main_window: "MainWindow", *args):
    main_window.input_faces_favorites_filter_worker.stop_thread()

    search_text = main_window.inputFacesFavoritesSearchBox.text().lower()

    items_snapshot = []
    for i in range(main_window.inputFacesFavoritesList.count()):
        item = main_window.inputFacesFavoritesList.item(i)
        item_widget = main_window.inputFacesFavoritesList.itemWidget(item)
        if item_widget is not None:
            items_snapshot.append((i, item_widget.media_path))

    worker = main_window.input_faces_favorites_filter_worker
    worker.search_text = search_text
    worker.items_snapshot = items_snapshot
    worker.start()


def ensure_embedding_filter_worker(main_window: "MainWindow"):
    """Recreate the embeddings filter after a tab switch retires the previous one."""
    from app.ui.widgets import ui_workers

    worker = getattr(main_window, "merged_embeddings_filter_worker", None)
    if worker is not None and not getattr(worker, "_retired", False):
        return worker
    worker = ui_workers.FilterWorker(
        main_window=main_window, search_text="", filter_list="merged_embeddings"
    )
    main_window.merged_embeddings_filter_worker = worker
    return worker


def _list_widget_alive(filter_list_widget) -> bool:
    if filter_list_widget is None or filter_list_widget is False:
        return False
    try:
        filter_list_widget.isVisible()
    except RuntimeError:
        return False
    return True


def filter_merged_embeddings(main_window: "MainWindow", *args):
    if getattr(main_window, "_closing", False):
        return
    ensure_embedding_filter_worker(main_window)
    worker = getattr(main_window, "merged_embeddings_filter_worker", None)
    if worker is None or getattr(worker, "_retired", False):
        return
    worker.stop_thread()

    # Capture all Qt widget data in the main thread before starting the worker
    search_box = getattr(main_window, "inputEmbeddingsSearchBox", None)
    search_text = search_box.text().lower() if search_box is not None else ""

    items_snapshot = []
    embeddings_list = getattr(main_window, "inputEmbeddingsList", None)
    if embeddings_list is not None:
        for i in range(embeddings_list.count()):
            item = embeddings_list.item(i)
            item_widget = embeddings_list.itemWidget(item)
            if item_widget is not None:
                items_snapshot.append((i, item_widget.embedding_name))

    worker.search_text = search_text
    worker.items_snapshot = items_snapshot
    worker.filter_list_widget = embeddings_list
    worker.start()


def update_filtered_list(
    main_window: "MainWindow",
    filter_list_widget: QtWidgets.QListWidget,
    visible_indices: list,
    snapshot_size: int = 0,
    is_current=None,
):
    if not _list_widget_alive(filter_list_widget) or (
        is_current is not None and not is_current()
    ):
        return
    # Defer hide/show work to the next event loop tick so pending paint events can
    # complete naturally without pumping the queue inside this function.
    sequence = getattr(filter_list_widget, "_pending_filter_sequence", 0) + 1
    filter_list_widget._pending_filter_sequence = sequence

    def apply_update():
        if not _list_widget_alive(filter_list_widget) or (
            is_current is not None and not is_current()
        ):
            return
        if getattr(filter_list_widget, "_pending_filter_sequence", None) != sequence:
            return

        filter_list_widget.setUpdatesEnabled(False)
        try:
            # Only manage items that existed at snapshot time; items added after the
            # snapshot was captured (index >= snapshot_size) are left visible so they
            # are not accidentally hidden by a stale filter result.
            limit = snapshot_size if snapshot_size > 0 else filter_list_widget.count()
            for i in range(min(limit, filter_list_widget.count())):
                filter_list_widget.item(i).setHidden(True)

            # Show only the items in the visible_indices list
            for i in visible_indices:
                if i < filter_list_widget.count():
                    filter_list_widget.item(i).setHidden(False)
        finally:
            filter_list_widget.setUpdatesEnabled(True)
            filter_list_widget.viewport().update()

    QtCore.QTimer.singleShot(0, apply_update)
