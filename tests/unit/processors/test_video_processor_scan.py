from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from app.processors.video_processor import VideoProcessor
from app.processors.video_utils.sequential_detector import SequentialDetector


def _setup_sequential_detector(
    processor,
    *,
    last_detected_faces=None,
    smoothed_kps=None,
    smoothed_dense_kps=None,
    smoothed_dense_kps_203=None,
):
    """Attach a real SequentialDetector to a bare-constructed processor.

    PR #176 moved the temporal-smoothing state (last_detected_faces /
    _smoothed_kps / _smoothed_dense_kps / _smoothed_dense_kps_203) and the
    per-frame detection logic out of VideoProcessor into a dedicated
    SequentialDetector class. Tests that build their VideoProcessor via
    __new__() must wire up the corresponding attribute on the processor.

    Returns the attached SequentialDetector so callers can patch its `run`
    method or read its state in assertions.
    """
    sd = SequentialDetector(processor.main_window)
    sd.last_detected_faces = (
        list(last_detected_faces) if last_detected_faces is not None else []
    )
    sd._smoothed_kps = dict(smoothed_kps) if smoothed_kps is not None else {}
    sd._smoothed_dense_kps = (
        dict(smoothed_dense_kps) if smoothed_dense_kps is not None else {}
    )
    sd._smoothed_dense_kps_203 = (
        dict(smoothed_dense_kps_203) if smoothed_dense_kps_203 is not None else {}
    )
    processor.sequential_detector = sd
    return sd


class _DummyCapture:
    def isOpened(self):
        return True

    def set(self, *_args, **_kwargs):
        return True


class _DummyTargetFace:
    def __init__(self, face_id, embeddings):
        self.face_id = face_id
        self._embeddings = embeddings

    def get_embedding(self, recognition_model):
        return self._embeddings.get(recognition_model)


def _empty_scan_detection_result():
    return (
        np.empty((0, 4), dtype=np.float32),
        np.empty((0, 5, 2), dtype=np.float32),
        np.empty((0, 68, 2), dtype=np.float32),
        np.empty((0, 203, 2), dtype=np.float32),
        None,
        [],
    )


def _make_target_snapshot(face_id, embeddings_by_model=None):
    return {
        str(face_id): {
            "face_id": str(face_id),
            "embeddings_by_model": embeddings_by_model or {},
        }
    }


def test_filter_scan_control_keeps_only_allowlisted_keys():
    filtered = VideoProcessor._filter_scan_control(
        {
            "DetectorScoreSlider": 42,
            "FaceTrackingEnableToggle": True,
            "SimilarityTypeSelection": "Pearl",
            "IgnoredControl": "skip",
        }
    )

    assert filtered == {
        "DetectorScoreSlider": 42,
        "FaceTrackingEnableToggle": True,
        "SimilarityTypeSelection": "Pearl",
    }


def test_filter_scan_face_params_keeps_only_threshold_for_target_faces():
    filtered = VideoProcessor._filter_scan_face_params(
        {
            "face_1": {
                "SimilarityThresholdSlider": 61,
                "FaceExpressionEnableBothToggle": True,
            },
            "face_2": {"SimilarityThresholdSlider": 75},
        },
        ["face_1"],
    )

    assert filtered == {
        "face_1": {
            "SimilarityThresholdSlider": 61,
        }
    }


def test_get_issue_scan_unavailable_reason_rejects_marker_enabled_vr180_within_range():
    reason = VideoProcessor.get_issue_scan_unavailable_reason(
        {"VR180ModeEnableToggle": False},
        scan_ranges=[(10, 20)],
        markers={
            15: {
                "control": {
                    "VR180ModeEnableToggle": True,
                }
            }
        },
    )

    assert reason == "Issue scans are not supported while VR180 mode is enabled."


def test_get_issue_scan_unavailable_reason_allows_marker_enabled_vr180_outside_range():
    reason = VideoProcessor.get_issue_scan_unavailable_reason(
        {"VR180ModeEnableToggle": False},
        scan_ranges=[(10, 20)],
        markers={
            25: {
                "control": {
                    "VR180ModeEnableToggle": True,
                }
            }
        },
    )

    assert reason is None


def test_get_issue_scan_unavailable_reason_rejects_mixed_ranges_when_one_uses_vr180():
    reason = VideoProcessor.get_issue_scan_unavailable_reason(
        {"VR180ModeEnableToggle": False},
        scan_ranges=[(0, 5), (10, 20)],
        markers={
            12: {
                "control": {
                    "VR180ModeEnableToggle": True,
                }
            }
        },
    )

    assert reason == "Issue scans are not supported while VR180 mode is enabled."


def test_get_issue_scan_unavailable_reason_allows_range_when_start_marker_turns_vr180_off():
    reason = VideoProcessor.get_issue_scan_unavailable_reason(
        {"VR180ModeEnableToggle": True},
        scan_ranges=[(10, 20)],
        markers={
            10: {
                "control": {
                    "VR180ModeEnableToggle": False,
                }
            },
            30: {
                "control": {
                    "VR180ModeEnableToggle": True,
                }
            },
        },
        fallback_control={"VR180ModeEnableToggle": True},
    )

    assert reason is None


def test_get_issue_scan_unavailable_reason_rejects_live_vr180_when_no_start_marker_override():
    reason = VideoProcessor.get_issue_scan_unavailable_reason(
        {"VR180ModeEnableToggle": True},
        scan_ranges=[(10, 20)],
        markers={
            30: {
                "control": {
                    "VR180ModeEnableToggle": False,
                }
            }
        },
        fallback_control={"VR180ModeEnableToggle": True},
    )

    assert reason == "Issue scans are not supported while VR180 mode is enabled."


def test_scan_issue_frames_restores_dense_smoothing_state():
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.media_path = "dummy.mp4"
    processor.media_rotation = 0
    processor.fps = 30.0
    processor.current_frame_number = 0
    processor.main_window = SimpleNamespace(
        control={},
        parameters={},
        target_faces={},
        dropped_frames=set(),
        markers={},
        videoSeekSlider=SimpleNamespace(value=lambda: 7),
    )
    sd = _setup_sequential_detector(
        processor,
        last_detected_faces=[{"id": 1}],
        smoothed_kps={1: np.array([[1.0, 2.0]], dtype=np.float32)},
        smoothed_dense_kps={1: np.array([[3.0, 4.0]], dtype=np.float32)},
        smoothed_dense_kps_203={1: np.array([[5.0, 6.0]], dtype=np.float32)},
    )
    processor._get_target_input_height = lambda: 256

    with (
        patch(
            "app.processors.video_processor.cv2.VideoCapture",
            return_value=_DummyCapture(),
        ),
        patch("app.processors.video_processor.misc_helpers.release_capture"),
    ):
        result = processor.scan_issue_frames(
            scan_ranges=[(1, 0)],
            base_control={},
            base_params={},
            target_faces_snapshot={},
            reset_frame_number=3,
        )

    assert result == {
        "issue_frames_by_face": {},
        "frames_scanned": 0,
        "faces_with_issues": 0,
        "cancelled": False,
    }
    np.testing.assert_array_equal(
        sd._smoothed_dense_kps[1], np.array([[3.0, 4.0]], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        sd._smoothed_kps[1], np.array([[1.0, 2.0]], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        sd._smoothed_dense_kps_203[1],
        np.array([[5.0, 6.0]], dtype=np.float32),
    )
    assert sd.last_detected_faces == [{"id": 1}]
    assert processor.current_frame_number == 3


def test_scan_issue_frames_rejects_when_marker_enables_vr180():
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.media_path = "dummy.mp4"
    processor.media_rotation = 0
    processor.fps = 30.0
    processor.current_frame_number = 0
    processor.main_window = SimpleNamespace(
        control={"VR180ModeEnableToggle": False},
        parameters={},
        target_faces={},
        dropped_frames=set(),
        markers={10: {"control": {"VR180ModeEnableToggle": True}}},
        videoSeekSlider=SimpleNamespace(value=lambda: 0),
    )
    _setup_sequential_detector(processor)

    with pytest.raises(RuntimeError, match="Issue scans are not supported"):
        processor.scan_issue_frames(
            scan_ranges=[(0, 15)],
            base_control={},
            base_params={},
            target_faces_snapshot={},
            reset_frame_number=0,
        )


def test_describe_issue_scan_scope_uses_normalized_effective_ranges():
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.max_frame_number = 100
    processor.main_window = SimpleNamespace(
        job_marker_pairs=[(20, 30), (10, 25), (40, None)]
    )

    scope_text = processor.describe_issue_scan_scope([(10, 30), (40, 100)])

    assert scope_text == "Scanning 1 marked range and record start frame 40 to end"


def test_describe_issue_scan_scope_uses_raw_open_start_when_ranges_merge():
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.max_frame_number = 100
    processor.main_window = SimpleNamespace(job_marker_pairs=[(10, 30), (20, None)])

    scope_text = processor.describe_issue_scan_scope([(10, 100)])

    assert scope_text == "Scanning 1 marked range and record start frame 20 to end"


def test_build_issue_scan_state_segments_switches_only_at_marker_boundaries():
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.main_window = SimpleNamespace(markers={5: {"id": 5}, 8: {"id": 8}})
    resolved_frames = []

    def fake_resolve(frame_number, *_args, **_kwargs):
        resolved_frames.append(frame_number)
        return {"frame": frame_number}, {"params": frame_number}

    processor._resolve_scan_state_for_frame = fake_resolve

    segments = processor._build_issue_scan_state_segments(
        [(3, 10)],
        {},
        {},
        {},
    )

    assert resolved_frames == [3, 5, 8]
    assert segments == [
        (3, 4, {"frame": 3}, {"params": 3}),
        (5, 7, {"frame": 5}, {"params": 5}),
        (8, 10, {"frame": 8}, {"params": 8}),
    ]


def test_resolve_scan_state_uses_control_defaults_snapshot_not_live_widgets():
    processor = VideoProcessor.__new__(VideoProcessor)

    class _FailingWidgets:
        def items(self):
            raise AssertionError(
                "parameter_widgets should not be read in scan state resolution"
            )

    processor.main_window = SimpleNamespace(
        markers={},
        parameter_widgets=_FailingWidgets(),
        control={"DetectorModelSelection": "live"},
        default_parameters=SimpleNamespace(data={"SimilarityThresholdSlider": 50}),
        target_faces={},
    )

    with patch(
        "app.processors.video_processor.video_control_actions._get_marker_data_for_position",
        return_value={
            "parameters": {},
            "control": {
                "DetectorModelSelection": "marker",
                "IgnoredControl": "marker-only",
            },
        },
    ):
        local_control, local_params = processor._resolve_scan_state_for_frame(
            10,
            {"DetectorModelSelection": "base"},
            {},
            {},
            {
                "DetectorModelSelection": "default",
                "DetectorScoreSlider": 33,
                "IgnoredDefault": "skip",
            },
        )

    assert local_control == {
        "DetectorModelSelection": "marker",
        "DetectorScoreSlider": 33,
    }
    assert local_params == {}


def test_resolve_scan_state_respects_explicitly_empty_target_faces_snapshot():
    processor = VideoProcessor.__new__(VideoProcessor)

    processor.main_window = SimpleNamespace(
        markers={},
        target_faces={"live-face": object()},
        default_parameters=SimpleNamespace(data={"SimilarityThresholdSlider": 50}),
    )

    with patch(
        "app.processors.video_processor.video_control_actions._get_marker_data_for_position",
        return_value={"parameters": {}, "control": {}},
    ):
        _local_control, local_params = processor._resolve_scan_state_for_frame(
            10,
            {},
            {},
            {},
            {},
        )

    assert local_params == {}


def test_resolve_scan_state_filters_non_scan_face_params_and_fills_defaults():
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.main_window = SimpleNamespace(
        markers={},
        target_faces={"live-face": object()},
        default_parameters=SimpleNamespace(
            data={
                "SimilarityThresholdSlider": 50,
                "FaceExpressionEnableBothToggle": True,
            }
        ),
    )

    with patch(
        "app.processors.video_processor.video_control_actions._get_marker_data_for_position",
        return_value={
            "parameters": {
                "face_1": {
                    "SimilarityThresholdSlider": 72,
                    "FaceExpressionEnableBothToggle": True,
                }
            },
            "control": {"IgnoredControl": "skip"},
        },
    ):
        local_control, local_params = processor._resolve_scan_state_for_frame(
            10,
            {"DetectorScoreSlider": 41, "IgnoredBase": "skip"},
            {"face_2": {"SimilarityThresholdSlider": 63}},
            {"face_1": {}, "face_2": {}},
            {"DetectorModelSelection": "SCRFD", "IgnoredDefault": "skip"},
        )

    assert local_control == {"DetectorModelSelection": "SCRFD"}
    assert local_params == {
        "face_1": {"SimilarityThresholdSlider": 72},
        "face_2": {"SimilarityThresholdSlider": 50},
    }


def test_prepare_issue_scan_match_context_uses_auto_snapshot_embeddings():
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.main_window = SimpleNamespace(
        default_parameters=SimpleNamespace(data={"SimilarityThresholdSlider": 50}),
    )
    target_faces_snapshot = _make_target_snapshot(
        "face_1",
        {
            "arcface_128": {
                "Auto": np.array([3.0], dtype=np.float32),
                "Opal": np.array([1.0], dtype=np.float32),
                "Pearl": np.array([2.0], dtype=np.float32),
            }
        },
    )

    match_context = processor._prepare_issue_scan_match_context(
        {
            "RecognitionModelSelection": "arcface_128",
            "SimilarityTypeSelection": "Pearl",
        },
        {"face_1": {"SimilarityThresholdSlider": 65}},
        target_faces_snapshot,
    )

    assert match_context["recognition_model"] == "arcface_128"
    assert match_context["similarity_type"] == "Pearl"
    prepared_targets = match_context["prepared_targets"]
    assert len(prepared_targets) == 1
    assert prepared_targets[0][0] == "face_1"
    assert prepared_targets[0][1] == 65.0
    np.testing.assert_array_equal(
        prepared_targets[0][2],
        np.array([2.0], dtype=np.float32),
    )


def test_prepare_issue_scan_target_faces_snapshot_uses_auto_similarity_mode():
    processor = VideoProcessor.__new__(VideoProcessor)
    run_recognize_calls = []

    class _TargetFaceWithoutEmbeddingAccess:
        def __init__(self):
            self.face_id = "face_1"
            self.cropped_face = np.zeros((8, 8, 3), dtype=np.uint8)

        def get_embedding(self, _recognition_model):
            raise AssertionError(
                "scan target snapshot should not call widget get_embedding"
            )

    def fake_run_recognize_direct(_img, _kps, similarity_type, recognition_model):
        run_recognize_calls.append((recognition_model, similarity_type))
        return np.array([3.0], dtype=np.float32), None

    processor.main_window = SimpleNamespace(
        target_faces={"face_1": _TargetFaceWithoutEmbeddingAccess()},
        default_parameters=SimpleNamespace(data={"SimilarityThresholdSlider": 50}),
        models_processor=SimpleNamespace(
            device="cpu",
            run_recognize_direct=fake_run_recognize_direct,
        ),
    )

    with patch.object(
        processor,
        "_build_issue_scan_state_segments",
        return_value=[
            (
                0,
                0,
                {
                    "RecognitionModelSelection": "arcface_128",
                    "SimilarityTypeSelection": "Opal",
                },
                {},
            ),
            (
                1,
                1,
                {
                    "RecognitionModelSelection": "arcface_128",
                    "SimilarityTypeSelection": "Pearl",
                },
                {},
            ),
        ],
    ):
        snapshot = processor.prepare_issue_scan_target_faces_snapshot(
            [(0, 1)],
            {},
            {},
            {},
        )

    assert run_recognize_calls == [
        ("arcface_128", "Opal"),
        ("arcface_128", "Pearl"),
    ]
    arc_emb = snapshot["face_1"]["embeddings_by_model"]["arcface_128"]
    np.testing.assert_array_equal(
        arc_emb["Opal"],
        np.array([3.0], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        arc_emb["Pearl"],
        np.array([3.0], dtype=np.float32),
    )


def test_scan_issue_frames_filters_scan_state_before_detection():
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.media_path = "dummy.mp4"
    processor.media_rotation = 0
    processor.fps = 30.0
    processor.current_frame_number = 0
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    captured = {}

    processor.main_window = SimpleNamespace(
        control={},
        parameters={},
        target_faces={},
        dropped_frames=set(),
        markers={},
        videoSeekSlider=SimpleNamespace(value=lambda: 0),
        editFacesButton=SimpleNamespace(isChecked=lambda: False),
        default_parameters=SimpleNamespace(data={"SimilarityThresholdSlider": 50}),
        models_processor=SimpleNamespace(device="cpu"),
    )
    _setup_sequential_detector(processor)
    processor._get_target_input_height = lambda: 256

    # This branch runs detection in VideoProcessor._run_sequential_detection.
    def fake_run(
        frame_rgb=None,
        local_control_for_worker=None,
        local_params_for_worker=None,
        frame_tensor=None,
        *,
        detector_control_override=None,
        frame_number=-1,
        **_kwargs,
    ):
        captured["local_control"] = local_control_for_worker
        captured["local_params"] = local_params_for_worker
        captured["detector_control_override"] = detector_control_override
        return _empty_scan_detection_result()

    with (
        patch(
            "app.processors.video_processor.cv2.VideoCapture",
            return_value=_DummyCapture(),
        ),
        patch(
            "app.processors.video_processor.misc_helpers.read_frame",
            return_value=(True, frame.copy()),
        ),
        patch("app.processors.video_processor.misc_helpers.seek_frame"),
        patch("app.processors.video_processor.misc_helpers.release_capture"),
        patch.object(processor, "_run_sequential_detection", side_effect=fake_run),
    ):
        result = processor.scan_issue_frames(
            scan_ranges=[(0, 0)],
            base_control={
                "DetectorScoreSlider": 42,
                "KPSSmoothingEnableToggle": False,
                "FaceEditorEnableToggle": True,
            },
            base_params={
                "face_1": {
                    "SimilarityThresholdSlider": 77,
                    "FaceExpressionEnableBothToggle": True,
                }
            },
            target_faces_snapshot={},
        )

    assert result == {
        "issue_frames_by_face": {},
        "frames_scanned": 1,
        "faces_with_issues": 0,
        "cancelled": False,
    }
    assert captured["local_control"] == {
        "DetectorScoreSlider": 42,
        "KPSSmoothingEnableToggle": False,
    }
    assert captured["local_params"] == {"face_1": {"SimilarityThresholdSlider": 77}}
    assert captured["detector_control_override"] == captured["local_control"]


def test_scan_issue_frames_uses_marker_resolved_resize_per_segment():
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.media_path = "dummy.mp4"
    processor.media_rotation = 0
    processor.fps = 30.0
    processor.current_frame_number = 0
    processor.last_detected_faces = []
    processor._smoothed_kps = {}
    processor._smoothed_dense_kps = {}
    processor._smoothed_dense_kps_203 = {}
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    preview_heights = []

    processor.main_window = SimpleNamespace(
        control={},
        parameters={},
        target_faces={},
        dropped_frames=set(),
        markers={},
        videoSeekSlider=SimpleNamespace(value=lambda: 0),
        editFacesButton=SimpleNamespace(isChecked=lambda: False),
        default_parameters=SimpleNamespace(data={"SimilarityThresholdSlider": 50}),
        models_processor=SimpleNamespace(device="cpu"),
    )

    def fake_read_frame(_capture, _rotation, preview_target_height=None):
        preview_heights.append(preview_target_height)
        return True, frame.copy()

    with (
        patch(
            "app.processors.video_processor.cv2.VideoCapture",
            return_value=_DummyCapture(),
        ),
        patch(
            "app.processors.video_processor.misc_helpers.read_frame",
            side_effect=fake_read_frame,
        ),
        patch("app.processors.video_processor.misc_helpers.seek_frame"),
        patch("app.processors.video_processor.misc_helpers.release_capture"),
        patch.object(
            processor,
            "_build_issue_scan_state_segments",
            return_value=[
                (0, 0, {"DetectorScoreSlider": 40}, {}),
                (
                    1,
                    1,
                    {
                        "GlobalInputResizeToggle": True,
                        "GlobalInputResizeSizeSelection": "720p",
                    },
                    {},
                ),
                (
                    2,
                    2,
                    {
                        "GlobalInputResizeToggle": True,
                        "GlobalInputResizeSizeSelection": "1080p",
                    },
                    {},
                ),
                (
                    3,
                    3,
                    {
                        "GlobalInputResizeToggle": False,
                        "GlobalInputResizeSizeSelection": "720p",
                    },
                    {},
                ),
            ],
        ),
        patch.object(
            processor,
            "_run_sequential_detection",
            return_value=_empty_scan_detection_result(),
        ),
    ):
        result = processor.scan_issue_frames(
            scan_ranges=[(0, 3)],
            base_control={},
            base_params={},
            target_faces_snapshot={},
        )

    assert result == {
        "issue_frames_by_face": {},
        "frames_scanned": 4,
        "faces_with_issues": 0,
        "cancelled": False,
    }
    assert preview_heights == [None, 720, 1080, None]


def test_scan_issue_frames_uses_explicit_target_height_when_segment_has_no_resize_state():
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.media_path = "dummy.mp4"
    processor.media_rotation = 0
    processor.fps = 30.0
    processor.current_frame_number = 0
    processor.last_detected_faces = []
    processor._smoothed_kps = {}
    processor._smoothed_dense_kps = {}
    processor._smoothed_dense_kps_203 = {}
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    preview_heights = []

    processor.main_window = SimpleNamespace(
        control={},
        parameters={},
        target_faces={},
        dropped_frames=set(),
        markers={},
        videoSeekSlider=SimpleNamespace(value=lambda: 0),
        editFacesButton=SimpleNamespace(isChecked=lambda: False),
        default_parameters=SimpleNamespace(data={"SimilarityThresholdSlider": 50}),
        models_processor=SimpleNamespace(device="cpu"),
    )

    def fake_read_frame(_capture, _rotation, preview_target_height=None):
        preview_heights.append(preview_target_height)
        return True, frame.copy()

    with (
        patch(
            "app.processors.video_processor.cv2.VideoCapture",
            return_value=_DummyCapture(),
        ),
        patch(
            "app.processors.video_processor.misc_helpers.read_frame",
            side_effect=fake_read_frame,
        ),
        patch("app.processors.video_processor.misc_helpers.seek_frame"),
        patch("app.processors.video_processor.misc_helpers.release_capture"),
        patch.object(
            processor,
            "_build_issue_scan_state_segments",
            return_value=[(0, 0, {"DetectorScoreSlider": 40}, {})],
        ),
        patch.object(
            processor,
            "_run_sequential_detection",
            return_value=_empty_scan_detection_result(),
        ),
    ):
        processor.scan_issue_frames(
            scan_ranges=[(0, 0)],
            target_height=256,
            base_control={},
            base_params={},
            target_faces_snapshot={},
        )

    assert preview_heights == [256]


def test_run_sequential_detection_passes_detector_control_override():
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.last_detected_faces = []
    processor._smoothed_kps = {}
    processor._smoothed_dense_kps = {}
    processor._smoothed_dense_kps_203 = {}
    captured = {}

    def fake_run_detect(*_args, **kwargs):
        captured["control_override"] = kwargs.get("control_override")
        return _empty_scan_detection_result()[:3]

    processor.main_window = SimpleNamespace(
        editFacesButton=SimpleNamespace(isChecked=lambda: False),
        models_processor=SimpleNamespace(device="cpu", run_detect=fake_run_detect),
    )

    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    override = {"FaceTrackingEnableToggle": True, "DetectorScoreSlider": 35}

    result = processor._run_sequential_detection(
        frame,
        {
            "DetectorModelSelection": "RetinaFace",
            "MaxFacesToDetectSlider": 1,
            "DetectorScoreSlider": 35,
            "LandmarkDetectToggle": False,
            "DetectFromPointsToggle": False,
            "AutoRotationToggle": False,
            "LandmarkMeanEyesToggle": False,
            "KPSSmoothingEnableToggle": False,
        },
        {},
        force_detection=True,
        detector_control_override=override,
    )

    assert result[0].shape == (0, 4)
    assert result[1].shape == (0, 5, 2)
    assert result[2].shape == (0, 68, 2)
    assert result[3] is None or (
        isinstance(result[3], np.ndarray) and result[3].shape == (0, 203, 2)
    )
    assert captured["control_override"] == override


def test_run_sequential_detection_handles_dense_203_shape_mismatch_with_smoothing_enabled():
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.last_detected_faces = []
    processor._smoothed_kps = {}
    processor._smoothed_dense_kps = {}
    processor._smoothed_dense_kps_203 = {}
    processor.current_frame_number = 12

    bboxes = np.array(
        [[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]], dtype=np.float32
    )
    kpss_5 = np.array(
        [
            [[1, 1], [2, 1], [1.5, 2], [1, 3], [2, 3]],
            [[21, 21], [22, 21], [21.5, 22], [21, 23], [22, 23]],
        ],
        dtype=np.float32,
    )
    dense_203 = np.zeros((1, 203, 2), dtype=np.float32)
    dense_203[0, :, 0] = 1.0
    dense_203[0, :, 1] = 2.0

    def fake_run_detect(*_args, **_kwargs):
        return bboxes.copy(), kpss_5.copy(), dense_203.copy()

    processor.main_window = SimpleNamespace(
        editFacesButton=SimpleNamespace(isChecked=lambda: False),
        models_processor=SimpleNamespace(device="cpu", run_detect=fake_run_detect),
    )

    frame = np.zeros((64, 64, 3), dtype=np.uint8)

    with patch("builtins.print") as mock_print:
        (
            bboxes_out,
            kpss_5_out,
            _kpss_out,
            kpss_203_out,
            _feeder_chw,
            _track_ids,
        ) = processor._run_sequential_detection(
            frame,
            {
                "DetectorModelSelection": "RetinaFace",
                "MaxFacesToDetectSlider": 2,
                "DetectorScoreSlider": 50,
                "LandmarkDetectToggle": True,
                "LandmarkDetectModelSelection": "203",
                "LandmarkDetectScoreSlider": 50,
                "DetectFromPointsToggle": False,
                "AutoRotationToggle": False,
                "LandmarkMeanEyesToggle": False,
                "KPSSmoothingEnableToggle": True,
                "KPSEmaAlphaSlider": 35,
            },
            {"face_1": {"FaceExpressionEnableBothToggle": True}},
            force_detection=True,
            frame_number=int(processor.current_frame_number),
        )

    assert bboxes_out.shape == (2, 4)
    assert kpss_5_out.shape == (2, 5, 2)
    assert isinstance(kpss_203_out, np.ndarray)
    assert kpss_203_out.shape == (1, 203, 2)
    mock_print.assert_called_once_with(
        "[WARN] Dense KPS_203 count mismatch on frame 12: "
        "kpss_5=2, dense_kps_203=1. Skipping dense 203 smoothing for missing faces."
    )


def test_run_sequential_detection_handles_dense_shape_mismatch_with_single_warning():
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.last_detected_faces = []
    processor._smoothed_kps = {}
    processor._smoothed_dense_kps = {}
    processor._smoothed_dense_kps_203 = {}
    processor.current_frame_number = 34

    bboxes = np.array(
        [[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]], dtype=np.float32
    )
    kpss_5 = np.array(
        [
            [[1, 1], [2, 1], [1.5, 2], [1, 3], [2, 3]],
            [[21, 21], [22, 21], [21.5, 22], [21, 23], [22, 23]],
        ],
        dtype=np.float32,
    )
    dense_kps = np.zeros((1, 68, 2), dtype=np.float32)
    dense_kps[0, :, 0] = 3.0
    dense_kps[0, :, 1] = 4.0

    def fake_run_detect(*_args, **_kwargs):
        return bboxes.copy(), kpss_5.copy(), dense_kps.copy()

    processor.main_window = SimpleNamespace(
        editFacesButton=SimpleNamespace(isChecked=lambda: False),
        models_processor=SimpleNamespace(device="cpu", run_detect=fake_run_detect),
    )

    frame = np.zeros((64, 64, 3), dtype=np.uint8)

    with patch("builtins.print") as mock_print:
        (
            bboxes_out,
            kpss_5_out,
            kpss_out,
            kpss_203_out,
            _feeder_chw,
            _track_ids,
        ) = processor._run_sequential_detection(
            frame,
            {
                "DetectorModelSelection": "RetinaFace",
                "MaxFacesToDetectSlider": 2,
                "DetectorScoreSlider": 50,
                "LandmarkDetectToggle": True,
                "LandmarkDetectModelSelection": "68",
                "LandmarkDetectScoreSlider": 50,
                "DetectFromPointsToggle": False,
                "AutoRotationToggle": False,
                "LandmarkMeanEyesToggle": False,
                "KPSSmoothingEnableToggle": True,
                "KPSEmaAlphaSlider": 35,
            },
            {},
            force_detection=True,
            frame_number=int(processor.current_frame_number),
        )

    assert bboxes_out.shape == (2, 4)
    assert kpss_5_out.shape == (2, 5, 2)
    assert isinstance(kpss_out, np.ndarray)
    assert kpss_out.shape == (1, 68, 2)
    assert kpss_203_out is None
    mock_print.assert_called_once_with(
        "[WARN] Dense KPS count mismatch on frame 34: "
        "kpss_5=2, dense_kps=1. Skipping dense smoothing for missing faces."
    )


def test_run_sequential_detection_does_not_warn_when_dense_counts_match():
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.last_detected_faces = []
    processor._smoothed_kps = {}
    processor._smoothed_dense_kps = {}
    processor._smoothed_dense_kps_203 = {}
    processor.current_frame_number = 56

    bboxes = np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float32)
    kpss_5 = np.array([[[1, 1], [2, 1], [1.5, 2], [1, 3], [2, 3]]], dtype=np.float32)
    dense_kps = np.zeros((1, 68, 2), dtype=np.float32)

    def fake_run_detect(*_args, **_kwargs):
        return bboxes.copy(), kpss_5.copy(), dense_kps.copy()

    processor.main_window = SimpleNamespace(
        editFacesButton=SimpleNamespace(isChecked=lambda: False),
        models_processor=SimpleNamespace(device="cpu", run_detect=fake_run_detect),
    )

    frame = np.zeros((64, 64, 3), dtype=np.uint8)

    with patch("builtins.print") as mock_print:
        (
            bboxes_out,
            kpss_5_out,
            kpss_out,
            kpss_203_out,
            _feeder_chw,
            _track_ids,
        ) = processor._run_sequential_detection(
            frame,
            {
                "DetectorModelSelection": "RetinaFace",
                "MaxFacesToDetectSlider": 1,
                "DetectorScoreSlider": 50,
                "LandmarkDetectToggle": True,
                "LandmarkDetectModelSelection": "68",
                "LandmarkDetectScoreSlider": 50,
                "DetectFromPointsToggle": False,
                "AutoRotationToggle": False,
                "LandmarkMeanEyesToggle": False,
                "KPSSmoothingEnableToggle": True,
                "KPSEmaAlphaSlider": 35,
            },
            {},
            force_detection=True,
        )

    assert bboxes_out.shape == (1, 4)
    assert kpss_5_out.shape == (1, 5, 2)
    assert isinstance(kpss_out, np.ndarray)
    assert kpss_out.shape == (1, 68, 2)
    assert kpss_203_out is None
    mock_print.assert_not_called()


def test_scan_issue_frames_reports_progress_per_frame_and_skips_dropped_runs():
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.media_path = "dummy.mp4"
    processor.media_rotation = 0
    processor.fps = 30.0
    processor.current_frame_number = 0
    processor.last_detected_faces = []
    processor._smoothed_kps = {}
    processor._smoothed_dense_kps = {}
    processor.main_window = SimpleNamespace(
        control={},
        parameters={},
        target_faces={
            "1": _DummyTargetFace(
                "1", {"arcface_128": np.array([1.0], dtype=np.float32)}
            )
        },
        dropped_frames={2, 3, 4, 11},
        markers={},
        videoSeekSlider=SimpleNamespace(value=lambda: 0),
        default_parameters=SimpleNamespace(data={"SimilarityThresholdSlider": 50}),
        models_processor=SimpleNamespace(device="cpu"),
    )
    processor._get_target_input_height = lambda: 256
    progress_updates = []
    seek_calls = []
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    def fake_read_frame(*_args, **_kwargs):
        return True, frame.copy()

    with (
        patch(
            "app.processors.video_processor.cv2.VideoCapture",
            return_value=_DummyCapture(),
        ),
        patch(
            "app.processors.video_processor.misc_helpers.read_frame",
            side_effect=fake_read_frame,
        ),
        patch(
            "app.processors.video_processor.misc_helpers.seek_frame",
            side_effect=lambda _capture, frame_number: seek_calls.append(frame_number),
        ),
        patch("app.processors.video_processor.misc_helpers.release_capture"),
        patch.object(
            processor,
            "_build_issue_scan_state_segments",
            return_value=[(0, 24, {}, {})],
        ),
        patch.object(
            processor,
            "_prepare_issue_scan_match_context",
            return_value={
                "recognition_model": "arcface_128",
                "similarity_type": "Opal",
                "prepared_targets": [],
            },
        ),
        patch.object(
            processor,
            "_run_sequential_detection",
            return_value=_empty_scan_detection_result(),
        ),
    ):
        result = processor.scan_issue_frames(
            scan_ranges=[(0, 24)],
            base_control={},
            base_params={},
            target_faces_snapshot=_make_target_snapshot("1"),
            progress_callback=lambda processed, total, frame_number: (
                progress_updates.append((processed, total, frame_number))
            ),
        )

    assert result == {
        "issue_frames_by_face": {
            "1": list(range(0, 2)) + list(range(5, 11)) + list(range(12, 25))
        },
        "frames_scanned": 21,
        "faces_with_issues": 1,
        "cancelled": False,
    }
    assert progress_updates == [
        (1, 21, 0),
        (2, 21, 1),
        (3, 21, 5),
        (4, 21, 6),
        (5, 21, 7),
        (6, 21, 8),
        (7, 21, 9),
        (8, 21, 10),
        (9, 21, 12),
        (10, 21, 13),
        (11, 21, 14),
        (12, 21, 15),
        (13, 21, 16),
        (14, 21, 17),
        (15, 21, 18),
        (16, 21, 19),
        (17, 21, 20),
        (18, 21, 21),
        (19, 21, 22),
        (20, 21, 23),
        (21, 21, 24),
    ]
    assert seek_calls == [0, 5, 12]


def test_scan_issue_frames_emits_incremental_issue_callback():
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.media_path = "dummy.mp4"
    processor.media_rotation = 0
    processor.fps = 30.0
    processor.current_frame_number = 0
    processor.last_detected_faces = []
    processor._smoothed_kps = {}
    processor._smoothed_dense_kps = {}
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    issue_updates = []

    processor.main_window = SimpleNamespace(
        control={},
        parameters={},
        target_faces={},
        dropped_frames=set(),
        markers={},
        videoSeekSlider=SimpleNamespace(value=lambda: 0),
        default_parameters=SimpleNamespace(data={"SimilarityThresholdSlider": 50}),
        models_processor=SimpleNamespace(device="cpu"),
    )
    processor._get_target_input_height = lambda: 256

    with (
        patch(
            "app.processors.video_processor.cv2.VideoCapture",
            return_value=_DummyCapture(),
        ),
        patch(
            "app.processors.video_processor.misc_helpers.read_frame",
            return_value=(True, frame.copy()),
        ),
        patch("app.processors.video_processor.misc_helpers.seek_frame"),
        patch("app.processors.video_processor.misc_helpers.release_capture"),
        patch.object(
            processor,
            "_build_issue_scan_state_segments",
            return_value=[(0, 0, {}, {})],
        ),
        patch.object(
            processor,
            "_prepare_issue_scan_match_context",
            return_value={
                "recognition_model": "arcface_128",
                "similarity_type": "Opal",
                "prepared_targets": [],
            },
        ),
        patch.object(
            processor,
            "_run_sequential_detection",
            return_value=_empty_scan_detection_result(),
        ),
    ):
        result = processor.scan_issue_frames(
            scan_ranges=[(0, 0)],
            base_control={},
            base_params={},
            target_faces_snapshot=_make_target_snapshot("1"),
            issue_found_callback=lambda face_id, frame_number: issue_updates.append(
                (face_id, frame_number)
            ),
        )

    assert result == {
        "issue_frames_by_face": {"1": [0]},
        "frames_scanned": 1,
        "faces_with_issues": 1,
        "cancelled": False,
    }
    assert issue_updates == [("1", 0)]


def test_scan_issue_frames_returns_partial_results_on_cancel():
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.media_path = "dummy.mp4"
    processor.media_rotation = 0
    processor.fps = 30.0
    processor.current_frame_number = 0
    processor.last_detected_faces = []
    processor._smoothed_kps = {}
    processor._smoothed_dense_kps = {}
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    issue_updates = []
    cancel_state = {"count": 0}

    processor.main_window = SimpleNamespace(
        control={},
        parameters={},
        target_faces={},
        dropped_frames=set(),
        markers={},
        videoSeekSlider=SimpleNamespace(value=lambda: 0),
        default_parameters=SimpleNamespace(data={"SimilarityThresholdSlider": 50}),
        models_processor=SimpleNamespace(device="cpu"),
    )
    processor._get_target_input_height = lambda: 256

    def should_cancel():
        cancel_state["count"] += 1
        return cancel_state["count"] > 1

    with (
        patch(
            "app.processors.video_processor.cv2.VideoCapture",
            return_value=_DummyCapture(),
        ),
        patch(
            "app.processors.video_processor.misc_helpers.read_frame",
            return_value=(True, frame.copy()),
        ),
        patch("app.processors.video_processor.misc_helpers.seek_frame"),
        patch("app.processors.video_processor.misc_helpers.release_capture"),
        patch.object(
            processor,
            "_build_issue_scan_state_segments",
            return_value=[(0, 1, {}, {})],
        ),
        patch.object(
            processor,
            "_prepare_issue_scan_match_context",
            return_value={
                "recognition_model": "arcface_128",
                "similarity_type": "Opal",
                "prepared_targets": [],
            },
        ),
        patch.object(
            processor,
            "_run_sequential_detection",
            return_value=_empty_scan_detection_result(),
        ),
    ):
        result = processor.scan_issue_frames(
            scan_ranges=[(0, 1)],
            base_control={},
            base_params={},
            target_faces_snapshot=_make_target_snapshot("1"),
            issue_found_callback=lambda face_id, frame_number: issue_updates.append(
                (face_id, frame_number)
            ),
            is_cancelled=should_cancel,
        )

    assert result == {
        "issue_frames_by_face": {"1": [0]},
        "frames_scanned": 1,
        "faces_with_issues": 1,
        "cancelled": True,
    }
    assert issue_updates == [("1", 0)]


def test_scan_issue_frames_resets_tracker_before_and_after_tracking_scan():
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.media_path = "dummy.mp4"
    processor.media_rotation = 0
    processor.fps = 30.0
    processor.current_frame_number = 0
    processor.last_detected_faces = []
    processor._smoothed_kps = {}
    processor._smoothed_dense_kps = {}
    reset_calls = []
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    def fake_run_detect(*_args, **_kwargs):
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0, 5, 2), dtype=np.float32),
            np.empty((0, 68, 2), dtype=np.float32),
        )

    processor.main_window = SimpleNamespace(
        control={
            "FaceTrackingEnableToggle": True,
            "DetectorModelSelection": "RetinaFace",
            "MaxFacesToDetectSlider": 1,
            "DetectorScoreSlider": 50,
            "LandmarkDetectToggle": False,
            "LandmarkDetectModelSelection": "203",
            "LandmarkDetectScoreSlider": 50,
            "DetectFromPointsToggle": False,
            "AutoRotationToggle": False,
            "LandmarkMeanEyesToggle": False,
            "KPSSmoothingEnableToggle": False,
            "RecognitionModelSelection": "arcface_128",
            "SimilarityTypeSelection": "Opal",
        },
        parameters={},
        target_faces={},
        dropped_frames=set(),
        markers={},
        videoSeekSlider=SimpleNamespace(value=lambda: 0),
        default_parameters=SimpleNamespace(data={"SimilarityThresholdSlider": 50}),
        editFacesButton=SimpleNamespace(isChecked=lambda: False),
        models_processor=SimpleNamespace(
            device="cpu",
            run_detect=fake_run_detect,
            face_detectors=SimpleNamespace(
                reset_tracker=lambda: reset_calls.append("reset")
            ),
        ),
    )
    processor._get_target_input_height = lambda: 256

    with (
        patch(
            "app.processors.video_processor.cv2.VideoCapture",
            return_value=_DummyCapture(),
        ),
        patch(
            "app.processors.video_processor.misc_helpers.read_frame",
            return_value=(True, frame.copy()),
        ),
        patch("app.processors.video_processor.misc_helpers.seek_frame"),
        patch("app.processors.video_processor.misc_helpers.release_capture"),
    ):
        result = processor.scan_issue_frames(
            scan_ranges=[(0, 0)],
            base_control=processor.main_window.control,
            base_params={},
            target_faces_snapshot={},
            reset_frame_number=0,
        )

    assert result == {
        "issue_frames_by_face": {},
        "frames_scanned": 1,
        "faces_with_issues": 0,
        "cancelled": False,
    }
    assert reset_calls == ["reset", "reset"]


def test_scan_issue_frames_resets_tracker_when_marker_segment_enables_tracking():
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.media_path = "dummy.mp4"
    processor.media_rotation = 0
    processor.fps = 30.0
    processor.current_frame_number = 0
    processor.last_detected_faces = []
    processor._smoothed_kps = {}
    processor._smoothed_dense_kps = {}
    reset_calls = []
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    processor.main_window = SimpleNamespace(
        control={"FaceTrackingEnableToggle": False},
        parameters={},
        target_faces={},
        dropped_frames=set(),
        markers={},
        editFacesButton=SimpleNamespace(isChecked=lambda: False),
        videoSeekSlider=SimpleNamespace(value=lambda: 0),
        default_parameters=SimpleNamespace(data={"SimilarityThresholdSlider": 50}),
        models_processor=SimpleNamespace(
            device="cpu",
            face_detectors=SimpleNamespace(
                reset_tracker=lambda: reset_calls.append("reset")
            ),
        ),
    )
    processor._get_target_input_height = lambda: 256

    with (
        patch(
            "app.processors.video_processor.cv2.VideoCapture",
            return_value=_DummyCapture(),
        ),
        patch(
            "app.processors.video_processor.misc_helpers.read_frame",
            return_value=(True, frame.copy()),
        ),
        patch("app.processors.video_processor.misc_helpers.seek_frame"),
        patch("app.processors.video_processor.misc_helpers.release_capture"),
        patch.object(
            processor,
            "_build_issue_scan_state_segments",
            return_value=[
                (0, 0, {"FaceTrackingEnableToggle": False}, {}),
                (1, 1, {"FaceTrackingEnableToggle": True}, {}),
            ],
        ),
        patch.object(
            processor,
            "_prepare_issue_scan_match_context",
            return_value={
                "recognition_model": "arcface_128",
                "similarity_type": "Opal",
                "prepared_targets": [],
            },
        ),
        patch.object(
            processor,
            "_run_sequential_detection",
            return_value=_empty_scan_detection_result(),
        ),
    ):
        result = processor.scan_issue_frames(
            scan_ranges=[(0, 1)],
            base_control={"FaceTrackingEnableToggle": False},
            base_params={},
            target_faces_snapshot={},
            reset_frame_number=0,
        )

    assert result == {
        "issue_frames_by_face": {},
        "frames_scanned": 2,
        "faces_with_issues": 0,
        "cancelled": False,
    }
    assert reset_calls == ["reset", "reset", "reset"]


@pytest.mark.parametrize(
    ("changed_key", "first_value", "second_value"),
    [
        ("ByteTrackTrackThreshSlider", 40, 55),
        ("ByteTrackMatchThreshSlider", 80, 65),
        ("ByteTrackTrackBufferSlider", 30, 45),
    ],
)
def test_scan_issue_frames_resets_tracker_when_bytetrack_config_changes_between_tracking_segments(
    changed_key, first_value, second_value
):
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.media_path = "dummy.mp4"
    processor.media_rotation = 0
    processor.fps = 30.0
    processor.current_frame_number = 0
    processor.last_detected_faces = []
    processor._smoothed_kps = {}
    processor._smoothed_dense_kps = {}
    processor._smoothed_dense_kps_203 = {}
    reset_calls = []
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    local_controls_seen = []

    first_control = {
        "FaceTrackingEnableToggle": True,
        "ByteTrackTrackThreshSlider": 40,
        "ByteTrackMatchThreshSlider": 80,
        "ByteTrackTrackBufferSlider": 30,
    }
    second_control = dict(first_control)
    second_control[changed_key] = second_value

    processor.main_window = SimpleNamespace(
        control={"FaceTrackingEnableToggle": False},
        parameters={},
        target_faces={},
        dropped_frames=set(),
        markers={},
        editFacesButton=SimpleNamespace(isChecked=lambda: False),
        videoSeekSlider=SimpleNamespace(value=lambda: 0),
        default_parameters=SimpleNamespace(data={"SimilarityThresholdSlider": 50}),
        models_processor=SimpleNamespace(
            device="cpu",
            face_detectors=SimpleNamespace(
                reset_tracker=lambda: reset_calls.append("reset")
            ),
        ),
    )
    processor._get_target_input_height = lambda: 256

    def fake_run_sequential_detection(
        _frame_rgb,
        local_control,
        _local_params,
        frame_tensor=None,
        detector_control_override=None,
        **_kwargs,
    ):
        local_controls_seen.append(
            (
                dict(local_control),
                dict(detector_control_override or {}),
            )
        )
        return _empty_scan_detection_result()

    with (
        patch(
            "app.processors.video_processor.cv2.VideoCapture",
            return_value=_DummyCapture(),
        ),
        patch(
            "app.processors.video_processor.misc_helpers.read_frame",
            return_value=(True, frame.copy()),
        ),
        patch("app.processors.video_processor.misc_helpers.seek_frame"),
        patch("app.processors.video_processor.misc_helpers.release_capture"),
        patch.object(
            processor,
            "_build_issue_scan_state_segments",
            return_value=[
                (0, 0, first_control, {}),
                (1, 1, second_control, {}),
            ],
        ),
        patch.object(
            processor,
            "_prepare_issue_scan_match_context",
            return_value={
                "recognition_model": "arcface_128",
                "similarity_type": "Opal",
                "prepared_targets": [],
            },
        ),
        patch.object(
            processor,
            "_run_sequential_detection",
            side_effect=fake_run_sequential_detection,
        ),
    ):
        result = processor.scan_issue_frames(
            scan_ranges=[(0, 1)],
            base_control={"FaceTrackingEnableToggle": False},
            base_params={},
            target_faces_snapshot={},
            reset_frame_number=0,
        )

    assert result == {
        "issue_frames_by_face": {},
        "frames_scanned": 2,
        "faces_with_issues": 0,
        "cancelled": False,
    }
    assert reset_calls == ["reset", "reset", "reset"]
    assert local_controls_seen == [
        (first_control, first_control),
        (second_control, second_control),
    ]


def test_scan_issue_frames_keeps_tracker_when_bytetrack_config_is_unchanged_between_tracking_segments():
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.media_path = "dummy.mp4"
    processor.media_rotation = 0
    processor.fps = 30.0
    processor.current_frame_number = 0
    processor.last_detected_faces = []
    processor._smoothed_kps = {}
    processor._smoothed_dense_kps = {}
    processor._smoothed_dense_kps_203 = {}
    reset_calls = []
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    shared_control = {
        "FaceTrackingEnableToggle": True,
        "ByteTrackTrackThreshSlider": 40,
        "ByteTrackMatchThreshSlider": 80,
        "ByteTrackTrackBufferSlider": 30,
    }

    processor.main_window = SimpleNamespace(
        control={"FaceTrackingEnableToggle": False},
        parameters={},
        target_faces={},
        dropped_frames=set(),
        markers={},
        editFacesButton=SimpleNamespace(isChecked=lambda: False),
        videoSeekSlider=SimpleNamespace(value=lambda: 0),
        default_parameters=SimpleNamespace(data={"SimilarityThresholdSlider": 50}),
        models_processor=SimpleNamespace(
            device="cpu",
            face_detectors=SimpleNamespace(
                reset_tracker=lambda: reset_calls.append("reset")
            ),
        ),
    )
    processor._get_target_input_height = lambda: 256

    with (
        patch(
            "app.processors.video_processor.cv2.VideoCapture",
            return_value=_DummyCapture(),
        ),
        patch(
            "app.processors.video_processor.misc_helpers.read_frame",
            return_value=(True, frame.copy()),
        ),
        patch("app.processors.video_processor.misc_helpers.seek_frame"),
        patch("app.processors.video_processor.misc_helpers.release_capture"),
        patch.object(
            processor,
            "_build_issue_scan_state_segments",
            return_value=[
                (0, 0, shared_control, {}),
                (1, 1, dict(shared_control), {}),
            ],
        ),
        patch.object(
            processor,
            "_prepare_issue_scan_match_context",
            return_value={
                "recognition_model": "arcface_128",
                "similarity_type": "Opal",
                "prepared_targets": [],
            },
        ),
        patch.object(
            processor,
            "_run_sequential_detection",
            return_value=_empty_scan_detection_result(),
        ),
    ):
        result = processor.scan_issue_frames(
            scan_ranges=[(0, 1)],
            base_control={"FaceTrackingEnableToggle": False},
            base_params={},
            target_faces_snapshot={},
            reset_frame_number=0,
        )

    assert result == {
        "issue_frames_by_face": {},
        "frames_scanned": 2,
        "faces_with_issues": 0,
        "cancelled": False,
    }
    assert reset_calls == ["reset", "reset"]


def test_scan_issue_frames_resets_tracker_when_tracking_re_enters_after_disabled_segment():
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.media_path = "dummy.mp4"
    processor.media_rotation = 0
    processor.fps = 30.0
    processor.current_frame_number = 0
    processor.last_detected_faces = []
    processor._smoothed_kps = {}
    processor._smoothed_dense_kps = {}
    reset_calls = []
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    processor.main_window = SimpleNamespace(
        control={"FaceTrackingEnableToggle": False},
        parameters={},
        target_faces={},
        dropped_frames=set(),
        markers={},
        editFacesButton=SimpleNamespace(isChecked=lambda: False),
        videoSeekSlider=SimpleNamespace(value=lambda: 0),
        default_parameters=SimpleNamespace(data={"SimilarityThresholdSlider": 50}),
        models_processor=SimpleNamespace(
            device="cpu",
            face_detectors=SimpleNamespace(
                reset_tracker=lambda: reset_calls.append("reset")
            ),
        ),
    )
    processor._get_target_input_height = lambda: 256

    with (
        patch(
            "app.processors.video_processor.cv2.VideoCapture",
            return_value=_DummyCapture(),
        ),
        patch(
            "app.processors.video_processor.misc_helpers.read_frame",
            return_value=(True, frame.copy()),
        ),
        patch("app.processors.video_processor.misc_helpers.seek_frame"),
        patch("app.processors.video_processor.misc_helpers.release_capture"),
        patch.object(
            processor,
            "_build_issue_scan_state_segments",
            return_value=[
                (0, 0, {"FaceTrackingEnableToggle": True}, {}),
                (1, 1, {"FaceTrackingEnableToggle": False}, {}),
                (2, 2, {"FaceTrackingEnableToggle": True}, {}),
            ],
        ),
        patch.object(
            processor,
            "_prepare_issue_scan_match_context",
            return_value={
                "recognition_model": "arcface_128",
                "similarity_type": "Opal",
                "prepared_targets": [],
            },
        ),
        patch.object(
            processor,
            "_run_sequential_detection",
            return_value=_empty_scan_detection_result(),
        ),
    ):
        result = processor.scan_issue_frames(
            scan_ranges=[(0, 2)],
            base_control={"FaceTrackingEnableToggle": False},
            base_params={},
            target_faces_snapshot={},
            reset_frame_number=0,
        )

    assert result == {
        "issue_frames_by_face": {},
        "frames_scanned": 3,
        "faces_with_issues": 0,
        "cancelled": False,
    }
    assert reset_calls == ["reset", "reset", "reset"]


def test_scan_issue_frames_clears_sequential_state_when_tracking_re_enters():
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.media_path = "dummy.mp4"
    processor.media_rotation = 0
    processor.fps = 30.0
    processor.current_frame_number = 0
    processor.last_detected_faces = [{"persisted": True}]
    processor._smoothed_kps = {1: np.array([[1.0, 2.0]], dtype=np.float32)}
    processor._smoothed_dense_kps = {1: np.array([[3.0, 4.0]], dtype=np.float32)}
    processor._smoothed_dense_kps_203 = {1: np.array([[5.0, 6.0]], dtype=np.float32)}
    reset_state_snapshots = []
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    processor.main_window = SimpleNamespace(
        control={"FaceTrackingEnableToggle": False},
        parameters={},
        target_faces={},
        dropped_frames=set(),
        markers={},
        editFacesButton=SimpleNamespace(isChecked=lambda: False),
        videoSeekSlider=SimpleNamespace(value=lambda: 0),
        default_parameters=SimpleNamespace(data={"SimilarityThresholdSlider": 50}),
        models_processor=SimpleNamespace(
            device="cpu",
            face_detectors=SimpleNamespace(reset_tracker=lambda: None),
        ),
    )
    processor._get_target_input_height = lambda: 256

    def fake_prepare_issue_scan_match_context(*_args, **_kwargs):
        return {
            "recognition_model": "arcface_128",
            "similarity_type": "Opal",
            "prepared_targets": [],
        }

    def fake_run_sequential_detection(*_args, **_kwargs):
        reset_state_snapshots.append(
            (
                list(processor.last_detected_faces),
                dict(processor._smoothed_kps),
                dict(processor._smoothed_dense_kps),
                dict(processor._smoothed_dense_kps_203),
            )
        )
        processor.last_detected_faces = [
            {"from_segment": processor.current_frame_number}
        ]
        processor._smoothed_kps = {
            processor.current_frame_number: np.array([[9.0, 9.0]], dtype=np.float32)
        }
        processor._smoothed_dense_kps = {
            processor.current_frame_number: np.array([[8.0, 8.0]], dtype=np.float32)
        }
        processor._smoothed_dense_kps_203 = {
            processor.current_frame_number: np.array([[7.0, 7.0]], dtype=np.float32)
        }
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0, 5, 2), dtype=np.float32),
            np.empty((0, 68, 2), dtype=np.float32),
            np.empty((0, 203, 2), dtype=np.float32),
            None,
            None,
        )

    with (
        patch(
            "app.processors.video_processor.cv2.VideoCapture",
            return_value=_DummyCapture(),
        ),
        patch(
            "app.processors.video_processor.misc_helpers.read_frame",
            return_value=(True, frame.copy()),
        ),
        patch("app.processors.video_processor.misc_helpers.seek_frame"),
        patch("app.processors.video_processor.misc_helpers.release_capture"),
        patch.object(
            processor,
            "_build_issue_scan_state_segments",
            return_value=[
                (0, 0, {"FaceTrackingEnableToggle": True}, {}),
                (1, 1, {"FaceTrackingEnableToggle": False}, {}),
                (2, 2, {"FaceTrackingEnableToggle": True}, {}),
            ],
        ),
        patch.object(
            processor,
            "_prepare_issue_scan_match_context",
            side_effect=fake_prepare_issue_scan_match_context,
        ),
        patch.object(
            processor,
            "_run_sequential_detection",
            side_effect=fake_run_sequential_detection,
        ),
    ):
        result = processor.scan_issue_frames(
            scan_ranges=[(0, 2)],
            base_control={"FaceTrackingEnableToggle": False},
            base_params={},
            target_faces_snapshot={},
            reset_frame_number=0,
        )

    assert result == {
        "issue_frames_by_face": {},
        "frames_scanned": 3,
        "faces_with_issues": 0,
        "cancelled": False,
    }
    assert reset_state_snapshots[0] == ([], {}, {}, {})
    assert reset_state_snapshots[2] == ([], {}, {}, {})
    np.testing.assert_array_equal(
        processor._smoothed_dense_kps_203[1],
        np.array([[5.0, 6.0]], dtype=np.float32),
    )
