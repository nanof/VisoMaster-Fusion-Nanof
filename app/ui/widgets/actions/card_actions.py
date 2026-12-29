from typing import TYPE_CHECKING, Dict
import uuid

import numpy
import cv2
import torch
import gc
from torchvision.transforms import v2
from PySide6 import QtGui

import app.ui.widgets.actions.common_actions as common_widget_actions
from app.ui.widgets.actions import list_view_actions
from app.helpers import input_face_favorites_storage, qt_lifecycle
from app.helpers.swap_all_match import swap_all_match_active
import app.helpers.miscellaneous as misc_helpers

if TYPE_CHECKING:
    from app.ui.main_ui import MainWindow

# Must match Detectors → Recognition Model default in settings_layout_data.py
_DEFAULT_RECOGNITION_MODEL = "Inswapper128ArcFace"
# Same 0–100 scale as SimilarityThresholdSlider's default. A discarded face
# stays hidden until the user presses Find Faces.
_REMOVED_FACE_MATCH_SCORE = 60.0


def _remember_removed_face_embeddings(main_window: "MainWindow", embedding_store) -> None:
    removed = getattr(main_window, "_removed_target_face_embeddings", None)
    if not isinstance(removed, list):
        removed = []
        main_window._removed_target_face_embeddings = removed
    for embedding in (embedding_store or {}).values():
        if embedding is None:
            continue
        try:
            removed.append(numpy.array(embedding, copy=True))
        except (TypeError, ValueError):
            continue


def _matches_removed_face(models_processor, embedding, removed) -> bool:
    for old in removed or []:
        try:
            if (
                models_processor.findCosineDistance(old, embedding)
                >= _REMOVED_FACE_MATCH_SCORE
            ):
                return True
        except (TypeError, ValueError):
            continue
    return False


def clear_target_faces(main_window: "MainWindow", refresh_frame=True):
    from app.ui.widgets.actions import video_control_actions

    if video_control_actions.block_if_issue_scan_active(
        main_window, "clear target faces"
    ):
        return

    if main_window.video_processor.processing:
        main_window.video_processor.stop_processing()
    main_window.targetFacesList.clear()

    for target_face in list(main_window.target_faces.values()):
        if hasattr(target_face, "embedding_store"):
            target_face.embedding_store.clear()
        if hasattr(target_face, "assigned_input_embedding"):
            target_face.assigned_input_embedding.clear()
        if hasattr(target_face, "assigned_input_faces"):
            target_face.assigned_input_faces.clear()
        if hasattr(target_face, "assigned_merged_embeddings"):
            target_face.assigned_merged_embeddings.clear()
        if hasattr(target_face, "aged_input_embedding"):
            target_face.aged_input_embedding.clear()
        if hasattr(target_face, "aged_kv_map"):
            target_face.aged_kv_map = None
        target_face.deleteLater()
    main_window.target_faces.clear()
    main_window.parameters.clear()
    if hasattr(main_window, "issue_frames_by_face"):
        main_window.issue_frames_by_face.clear()
    if hasattr(main_window, "issue_frames"):
        main_window.issue_frames.clear()
    if hasattr(main_window, "videoSeekSlider"):
        main_window.videoSeekSlider.issue_markers = set()
        main_window.videoSeekSlider.issue_markers_sorted = []
        main_window.videoSeekSlider.update()

    main_window.selected_target_face_id = None
    main_window.cur_selected_target_face_button = None
    # Set Parameter widget values to default
    common_widget_actions.set_widgets_values_using_face_id_parameters(
        main_window=main_window, face_id=None
    )
    video_control_actions.update_scan_review_button_states(main_window)

    # Force VRAM cleanup
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- DIRTY FLAG : CLEAR TARGETS ---
    if hasattr(main_window, "video_processor") and main_window.video_processor:
        main_window.video_processor.ui_state_is_dirty = True

    if refresh_frame:
        common_widget_actions.refresh_frame(main_window=main_window)


def destroy_input_face_buttons(main_window: "MainWindow"):
    """Tear down every input-face card and its list items.

    ``QListWidget.clear()`` destroys the C++ side of the cards it owns, so the
    dict must be emptied in the same step; otherwise the processing threads and
    the UI keep reading wrappers whose C++ object is gone.
    """
    input_face_buttons = list(main_window.input_faces.values())
    main_window.input_faces.clear()

    main_window.inputFacesList.clear()
    main_window.inputFacesFavoritesList.clear()

    for input_face in input_face_buttons:
        if hasattr(input_face, "embedding_store"):
            input_face.embedding_store.clear()
        if hasattr(input_face, "cropped_face"):
            input_face.cropped_face = None
        qt_lifecycle.delete_later(input_face)


def clear_input_faces(main_window: "MainWindow"):
    from app.ui.widgets.actions import video_control_actions

    if video_control_actions.block_if_issue_scan_active(
        main_window, "clear input faces"
    ):
        return

    destroy_input_face_buttons(main_window)

    for target_face in main_window.target_faces.values():
        target_face.assigned_input_faces = {}
        target_face.calculate_assigned_input_embedding()

    # Force VRAM cleanup
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- DIRTY FLAG : CLEAR INPUTS ---
    if hasattr(main_window, "video_processor") and main_window.video_processor:
        main_window.video_processor.ui_state_is_dirty = True

    common_widget_actions.refresh_frame(main_window=main_window)

    input_face_favorites_storage.load_persisted_favorites(main_window)


def clear_merged_embeddings(main_window: "MainWindow"):
    from app.ui.widgets.actions import video_control_actions

    if video_control_actions.block_if_issue_scan_active(
        main_window, "clear merged embeddings"
    ):
        return

    list_view_actions.stop_embedding_filter_worker(main_window)
    main_window.inputEmbeddingsList.clear()

    for embed_button in list(main_window.merged_embeddings.values()):
        if hasattr(embed_button, "embedding_store"):
            embed_button.embedding_store.clear()
        if hasattr(embed_button, "kv_map"):
            embed_button.kv_map = None
        embed_button.deleteLater()

    main_window.merged_embeddings.clear()
    states = getattr(main_window, "embedding_tab_states", None)
    tabs = getattr(main_window, "embeddingTabs", None)
    if states and tabs is not None:
        idx = tabs.currentIndex()
        if 0 <= idx < len(states):
            states[idx]["embeddings"] = main_window.merged_embeddings
            states[idx]["filename"] = ""
            states[idx]["list_widget"] = main_window.inputEmbeddingsList
    main_window.loaded_embedding_filename = ""
    list_view_actions.update_active_embedding_tab_title(main_window)

    for target_face in main_window.target_faces.values():
        target_face.assigned_merged_embeddings = {}
        target_face.calculate_assigned_input_embedding()

    # Force VRAM cleanup
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- DIRTY FLAG : CLEAR MERGED EMBEDDINGS ---
    if hasattr(main_window, "video_processor") and main_window.video_processor:
        main_window.video_processor.ui_state_is_dirty = True

    common_widget_actions.refresh_frame(main_window=main_window)


def uncheck_all_input_faces(main_window: "MainWindow"):
    # Uncheck All other input faces
    for input_face_button in qt_lifecycle.alive_values(main_window.input_faces):
        qt_lifecycle.set_checked(input_face_button, False)

    # Force Garbage Collection for dangling merged tensors
    gc.collect()
    # Force PyTorch to release cached VRAM back to the OS
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def uncheck_all_merged_embeddings(main_window: "MainWindow"):
    for embed_button in list_view_actions.get_all_merged_embeddings(main_window).values():
        embed_button.setChecked(False)

    # Force Garbage Collection for dangling merged tensors
    gc.collect()
    # Force PyTorch to release cached VRAM back to the OS
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def find_target_faces(main_window: "MainWindow", clear_removed_faces: bool = False):
    from app.ui.widgets.actions import video_control_actions

    if clear_removed_faces:
        main_window._removed_target_face_embeddings = []

    if video_control_actions.block_if_issue_scan_active(main_window, "find faces"):
        return
    if clear_removed_faces:  # The Find Faces button, not each image of a batch
        main_window.models_processor.forget_cancelled_builds()

    control = main_window.control.copy()
    video_processor = main_window.video_processor
    if video_processor.media_path:
        frame = None
        media_capture = video_processor.media_capture

        if video_processor.file_type == "image":
            frame = misc_helpers.read_image_file(video_processor.media_path)
        elif video_processor.file_type == "video" and media_capture:
            ret, frame = misc_helpers.read_frame(
                media_capture,
                video_processor.media_rotation,
                seek_to_frame_first=video_processor.current_frame_number,
            )
            if not ret or frame is None:
                frame = None
        elif video_processor.file_type in ("webcam", "screen") and media_capture:
            # Pass 0 for live capture rotation
            ret, frame = misc_helpers.read_frame(media_capture, 0)
            if not ret or frame is None:
                frame = None

        if frame is not None:
            frame_rgb = misc_helpers.bgr_uint8_to_rgb_contiguous(frame)

            img = torch.from_numpy(frame_rgb).to(
                main_window.models_processor.device
            )
            img = img.permute(2, 0, 1)
            if control.get("ManualRotationEnableToggle", False):
                img = v2.functional.rotate(
                    img,
                    angle=control.get("ManualRotationAngleSlider", 0),
                    interpolation=v2.InterpolationMode.BILINEAR,
                    expand=True,
                )

            _, kpss_5, _ = main_window.models_processor.run_detect(
                img,
                control.get("DetectorModelSelection", "retinaface_10g"),
                max_num=control.get("MaxFacesToDetectSlider", 1),
                score=float(control.get("DetectorScoreSlider", 50)) / 100.0,
                input_size=misc_helpers.detector_input_size_from_control(control),
                use_landmark_detection=control.get("LandmarkDetectToggle", False),
                landmark_detect_mode=control.get(
                    "LandmarkDetectModelSelection", "2D106Det"
                ),
                landmark_score=float(control.get("LandmarkDetectScoreSlider", 50))
                / 100.0,
                from_points=control.get("DetectFromPointsToggle", False),
                rotation_angles=[0]
                if not control.get("AutoRotationToggle", False)
                else [0, 90, 180, 270],
            )

            rec_model = str(
                control.get("RecognitionModelSelection", _DEFAULT_RECOGNITION_MODEL)
            )
            faces_list: list = []
            for face_kps in kpss_5:
                face_emb, cropped_img = main_window.models_processor.run_recognize_direct(
                    img,
                    face_kps,
                    str("Auto"),
                    rec_model,
                )
                if face_emb is None or cropped_img is None:
                    continue
                faces_list.append([face_kps, face_emb, cropped_img, img])

            if faces_list:
                # Loop through all faces in video frame
                for face in faces_list:
                    found = False
                    # Check if this face has already been found
                    for face_id, target_face in main_window.target_faces.items():
                        parameters = main_window.parameters[target_face.face_id]
                        threshhold = float(
                            parameters.get("SimilarityThresholdSlider", 60)
                        )
                        if main_window.models_processor.findCosineDistance(
                            target_face.get_embedding(rec_model),
                            face[1],
                        ) >= float(threshhold):
                            found = True
                            break
                    if not found and _matches_removed_face(
                        main_window.models_processor,
                        face[1],
                        getattr(main_window, "_removed_target_face_embeddings", []),
                    ):
                        found = True

                    if not found:
                        # ArcFace crop is float RGB HWC in ~0–255; QImage needs uint8 BGR.
                        _crop = face[2].detach().cpu()
                        face_np = _crop.numpy()
                        if face_np.dtype != numpy.uint8:
                            face_np = numpy.clip(face_np, 0.0, 255.0).astype(
                                numpy.uint8
                            )
                        face_img = numpy.ascontiguousarray(face_np[..., ::-1])

                        height, width, channel = face_img.shape
                        bytes_per_line = 3 * width
                        fmt_bgr = getattr(QtGui.QImage.Format, "Format_BGR888", None)
                        if fmt_bgr is not None:
                            q_image = QtGui.QImage(
                                face_img.data,
                                width,
                                height,
                                bytes_per_line,
                                fmt_bgr,
                            ).copy()
                        else:
                            q_image = QtGui.QImage(
                                face_img.data,
                                width,
                                height,
                                bytes_per_line,
                                QtGui.QImage.Format.Format_RGB888,
                            ).rgbSwapped().copy()

                        embedding_store: Dict[str, numpy.ndarray] = {}
                        selected_recognition_model = rec_model

                        # The embedding for the selected model was already calculated
                        embedding_store[str(selected_recognition_model)] = face[1]

                        face_id = str(uuid.uuid1())

                        # Pass QImage instead of Pixmap
                        list_view_actions.add_media_thumbnail_to_target_faces_list(
                            main_window, face_img, embedding_store, q_image, face_id
                        )

                        if (
                            control.get("KeepInputToggle", False)
                            or control.get("AutoSwapToggle", False)
                        ) and not swap_all_match_active(control):
                            new_target_face = main_window.target_faces.get(face_id)
                            if new_target_face:
                                # Assign checked Input Faces
                                qt_lifecycle.prune_dead(main_window.input_faces)
                                for (
                                    input_face_id,
                                    input_face_button,
                                ) in list(main_window.input_faces.items()):
                                    if input_face_button.isChecked():
                                        new_target_face.assigned_input_faces[
                                            input_face_id
                                        ] = input_face_button.embedding_store

                                # Assign checked Embeddings
                                for (
                                    embed_id,
                                    embed_button,
                                ) in main_window.merged_embeddings.items():
                                    if embed_button.isChecked():
                                        new_target_face.assigned_merged_embeddings[
                                            embed_id
                                        ] = embed_button.embedding_store

                                # Recalculate assigned embeddings
                                new_target_face.calculate_assigned_input_embedding()

            # Select the first target face if no target face is already selected
            if main_window.target_faces and not main_window.selected_target_face_id:
                list(main_window.target_faces.values())[0].click()

    if main_window.video_processor.processing:
        main_window.video_processor.stop_processing()
    common_widget_actions.refresh_frame(main_window)
    video_control_actions.update_scan_review_button_states(main_window)

    common_widget_actions.update_gpu_memory_progressbar(main_window)
