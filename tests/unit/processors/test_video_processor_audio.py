from __future__ import annotations

import queue
from pathlib import Path
from functools import partial
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from app.helpers import miscellaneous as misc_helpers
from app.helpers import recording_recovery
from app.processors.video_processor import VideoProcessor


class _RunResult:
    def __init__(self, returncode: int = 0, stderr: str = "", stdout: str = ""):
        self.returncode = returncode
        self.stderr = stderr
        self.stdout = stdout


def test_clear_single_frame_preview_caches_resets_all_preview_state():
    dummy = SimpleNamespace(
        _restorer_infer_cache={"frame_number": 1},
        _sync_preview_worker=object(),
        _last_requested_frame_num=7,
        _cached_raw_frame_media_path="video_a.mp4",
        _cached_raw_frame_number=12,
        _cached_raw_frame_target_height=720,
        _cached_raw_frame_bgr=np.zeros((2, 2, 3), dtype=np.uint8),
        _cached_raw_image_path="image_a.png",
        _cached_raw_image_target_height=1080,
        _cached_raw_image_bgr=np.ones((2, 2, 3), dtype=np.uint8),
        _seek_cached_frame=(12, np.ones((2, 2, 3), dtype=np.uint8)),
    )
    calls = {"cancel": 0, "clear_restorer": 0}

    def clear_restorer_infer_cache():
        dummy._restorer_infer_cache = None
        calls["clear_restorer"] += 1

    def cancel_single_frame_preview_state():
        dummy._sync_preview_worker = None
        calls["cancel"] += 1

    dummy.clear_restorer_infer_cache = clear_restorer_infer_cache
    dummy._cancel_single_frame_preview_state = cancel_single_frame_preview_state

    VideoProcessor._clear_single_frame_preview_caches(dummy)

    assert calls["clear_restorer"] == 1
    assert calls["cancel"] == 1
    assert dummy._restorer_infer_cache is None
    assert dummy._sync_preview_worker is None
    assert dummy._last_requested_frame_num is None
    assert dummy._cached_raw_frame_media_path is None
    assert dummy._cached_raw_frame_number is None
    assert dummy._cached_raw_frame_target_height is None
    assert dummy._cached_raw_frame_bgr is None
    assert dummy._cached_raw_image_path is None
    assert dummy._cached_raw_image_target_height is None
    assert dummy._cached_raw_image_bgr is None
    assert dummy._seek_cached_frame is None


def test_idle_stop_processing_preserves_sync_preview_worker():
    sync_worker = object()
    dummy = SimpleNamespace(
        processing=False,
        is_processing_segments=False,
        recording=False,
        _async_stop_in_progress=False,
        _sync_preview_worker=sync_worker,
        _current_single_frame_worker=None,
        _heavy_stop_thread=None,
        file_type="video",
        media_path="clip.mp4",
        media_capture=SimpleNamespace(isOpened=lambda: True),
        main_window=SimpleNamespace(videoSeekSlider=SimpleNamespace(value=lambda: 0)),
    )
    released = {"sync": False, "async": False}

    dummy._cancel_async_single_frame_preview = lambda: released.update({"async": True})
    dummy._cancel_single_frame_preview_state = lambda: released.update(
        {"async": True, "sync": True}
    )
    dummy._stop_recording_ffmpeg_input_stream = lambda: None
    dummy._wait_if_async_stop_pending = lambda: None

    import app.ui.widgets.actions.video_control_actions as vca

    vca.reset_media_buttons = lambda mw: None

    VideoProcessor.stop_processing(dummy)

    assert released["async"] is True
    assert released["sync"] is False
    assert dummy._sync_preview_worker is sync_worker


def test_process_current_frame_ignores_cached_video_frame_from_other_media(monkeypatch):
    read_calls = []
    displayed_frames = []
    started_workers = []
    fresh_frame_bgr = np.full((2, 3, 3), 77, dtype=np.uint8)

    dummy = SimpleNamespace(
        processing=False,
        is_processing_segments=False,
        main_window=SimpleNamespace(
            control={"DenoiserBaseSeedSlider": 220},
            videoSeekSlider=SimpleNamespace(value=lambda: 0),
            last_seek_read_failed=False,
            models_processor=SimpleNamespace(),
        ),
        file_type="video",
        media_capture=object(),
        current_frame_number=0,
        next_frame_to_display=0,
        media_path="video_b.mp4",
        media_rotation=0,
        max_frame_number=20,
        _last_requested_frame_num=None,
        _cached_raw_frame_media_path="video_a.mp4",
        _cached_raw_frame_number=0,
        _cached_raw_frame_target_height=None,
        _cached_raw_frame_bgr=np.full((2, 3, 3), 11, dtype=np.uint8),
        _seek_cached_frame=None,
        _get_target_input_height=lambda: None,
        _input_upscaler=lambda: None,
        display_current_frame=lambda **kwargs: displayed_frames.append(kwargs),
        start_frame_worker=lambda frame_number, frame, is_single_frame, synchronous, fit_on_complete: (
            started_workers.append(
                (
                    frame_number,
                    frame.copy(),
                    is_single_frame,
                    synchronous,
                    fit_on_complete,
                )
            )
            or "worker"
        ),
    )

    monkeypatch.setattr(
        "app.processors.video_processor.misc_helpers.seek_frame",
        lambda *_args, **_kwargs: None,
    )

    def fake_read_frame(*_args, **_kwargs):
        read_calls.append(True)
        return True, fresh_frame_bgr.copy()

    monkeypatch.setattr(
        "app.processors.video_processor.misc_helpers.read_frame", fake_read_frame
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    result = VideoProcessor.process_current_frame(dummy, synchronous=True)

    # This branch keeps no raw-frame cache: every single-frame request reads
    # the current media, so the stale frame of video_a can never be shown.
    assert result == "worker"
    assert read_calls == [True]
    assert displayed_frames == []
    assert len(started_workers) == 1
    assert np.array_equal(started_workers[0][1], fresh_frame_bgr[..., ::-1])


def test_mark_skipped_frame_tracks_reason_counts():
    noted: list[int] = []
    dummy = SimpleNamespace(
        skipped_frames=set(),
        total_skipped_frames=0,
        manual_dropped_skip_count=0,
        read_error_skip_count=0,
        recording=True,
        _recording_journal=SimpleNamespace(skip=noted.append),
    )

    VideoProcessor._mark_skipped_frame(dummy, 10, "manual_drop")
    VideoProcessor._mark_skipped_frame(dummy, 11, "read_error")

    assert noted == [10, 11]

    assert dummy.skipped_frames == {10, 11}
    assert dummy.total_skipped_frames == 2
    assert dummy.manual_dropped_skip_count == 1
    assert dummy.read_error_skip_count == 1


def test_identify_frame_segments_without_skips_uses_processing_start_frame():
    dummy = SimpleNamespace(processing_start_frame=100, skipped_frames=set())

    segments = VideoProcessor._identify_frame_segments(dummy, 120)

    assert segments == [(100, 120)]


def test_identify_frame_segments_handles_boundary_and_pre_start_skips():
    dummy = SimpleNamespace(
        processing_start_frame=100,
        skipped_frames={95, 100, 101, 105, 112},
    )

    segments = VideoProcessor._identify_frame_segments(dummy, 112)

    assert segments == [(102, 104), (106, 111)]


def test_extract_audio_segments_always_normalizes_to_containerized_aac(
    tmp_path, monkeypatch
):
    calls: list[list[str]] = []
    validation_results = iter([False, True])

    def fake_run(args, **kwargs):
        calls.append(list(args))
        return _RunResult()

    dummy = SimpleNamespace(
        fps=30.0,
        media_path=str(tmp_path / "input.mkv"),
        _validate_audio_file=lambda _: next(validation_results),
    )

    monkeypatch.setattr("subprocess.run", fake_run)

    ok, audio_files = VideoProcessor._extract_audio_segments(
        dummy, [(0, 29)], str(tmp_path)
    )

    assert ok is True
    assert len(audio_files) == 1
    assert audio_files[0].endswith(".m4a")

    first_call = calls[0]
    retry_call = calls[1]

    assert first_call[-1].endswith(".m4a")
    assert first_call[first_call.index("-c:a") + 1] == "aac"
    assert (
        first_call[first_call.index("-af") + 1]
        == "aresample=async=1:first_pts=0,apad=whole_dur=1.000000"
    )
    assert first_call[first_call.index("-map") + 1] == "0:a:0?"

    assert retry_call[-1].endswith(".m4a")
    assert retry_call[retry_call.index("-c:a") + 1] == "aac"
    assert (
        retry_call[retry_call.index("-af") + 1]
        == "aresample=async=1:first_pts=0,apad=whole_dur=1.000000"
    )


def test_extract_audio_segments_returns_failure_after_double_validation_failure(
    tmp_path, monkeypatch
):
    calls: list[list[str]] = []
    removed_paths: list[str] = []

    def fake_run(args, **kwargs):
        calls.append(list(args))
        return _RunResult()

    dummy = SimpleNamespace(
        fps=30.0,
        media_path=str(tmp_path / "input.mkv"),
        _validate_audio_file=lambda _: False,
    )

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr("os.remove", lambda path: removed_paths.append(path))

    ok, audio_files = VideoProcessor._extract_audio_segments(
        dummy, [(0, 29)], str(tmp_path)
    )

    assert ok is False
    assert audio_files == []
    assert len(calls) == 2
    assert removed_paths == [str(tmp_path / "audio_segment_0000.m4a")]


def test_concatenate_audio_segments_reencodes_concat_output_to_m4a(
    tmp_path, monkeypatch
):
    calls: list[list[str]] = []

    def fake_run(args, **kwargs):
        calls.append(list(args))
        return _RunResult()

    audio_files = []
    for name in ("seg_a.m4a", "seg_b.m4a"):
        path = tmp_path / name
        path.write_bytes(b"stub")
        audio_files.append(str(path))

    monkeypatch.setattr("subprocess.run", fake_run)

    output_path = VideoProcessor._concatenate_audio_segments(
        SimpleNamespace(), audio_files, str(tmp_path)
    )

    assert output_path == str(tmp_path / "audio_concatenated.m4a")
    assert len(calls) == 1

    concat_call = calls[0]
    manifest_path = Path(tmp_path / "concat_manifest.txt")
    manifest_text = manifest_path.read_text(encoding="utf-8")

    assert "file '" in manifest_text
    assert concat_call[concat_call.index("-c:a") + 1] == "aac"
    assert concat_call[concat_call.index("-af") + 1] == "aresample=async=1:first_pts=0"
    assert concat_call[-1].endswith(".m4a")


def _bind_temp_recording(dummy, journal=None):
    dummy._recording_journal = journal
    dummy._release_temp_recording = partial(
        VideoProcessor._release_temp_recording, dummy
    )
    dummy._default_recording_output_path = partial(
        VideoProcessor._default_recording_output_path, dummy
    )


def test_finalize_default_style_recording_uses_rebuilt_audio_when_frames_skipped(
    tmp_path, monkeypatch
):
    temp_file = tmp_path / "temp_output.mp4"
    temp_file.write_bytes(b"temp-video")
    rebuilt_audio = tmp_path / "rebuilt_audio.m4a"
    rebuilt_audio.write_bytes(b"temp-audio")
    final_output = tmp_path / "final_output.mp4"

    identify_calls: list[int] = []
    extract_calls: list[tuple[list[tuple[int, int]], str]] = []
    concat_calls: list[tuple[list[str], str]] = []
    ffmpeg_calls: list[list[str]] = []

    def fake_run(args, **kwargs):
        ffmpeg_calls.append(list(args))
        return _RunResult()

    q = queue.Queue()
    dummy = SimpleNamespace(
        feeder_thread=None,
        frames_to_display=[],
        frame_queue=q,
        join_and_clear_threads=lambda: None,
        _clear_frames_to_display_and_profiles=lambda: None,
        _clear_frame_and_raw_queues=lambda: None,
        gpu_memory_update_timer=SimpleNamespace(stop=lambda: None),
        preroll_timer=SimpleNamespace(stop=lambda: None),
        stop_live_sound=lambda: None,
        _stop_recording_ffmpeg_input_stream=lambda: None,
        _join_detection_pipeline_thread=lambda: None,
        media_capture=None,
        recording_sp=None,
        recording=True,
        processing=True,
        is_processing_segments=False,
        next_frame_to_display=31,
        max_frame_number=100,
        frames_written=30,
        fps=30.0,
        play_start_time=0.0,
        play_end_time=0.0,
        total_skipped_frames=2,
        tail_force_finalize_due_to_stall=False,
        consecutive_read_errors=0,
        _used_ffmpeg_cap=False,
        manual_dropped_skip_count=1,
        read_error_skip_count=1,
        temp_file=str(temp_file),
        media_path=str(tmp_path / "input.mkv"),
        stopped_by_error_limit=False,
        triggered_by_job_manager=False,
        processing_start_frame=10,
        last_displayed_frame=29,
        main_window=SimpleNamespace(
            control={
                "OutputMediaFolder": str(tmp_path),
                "AutoSaveWorkspaceToggle": False,
                "OpenOutputToggle": False,
            }
        ),
        _apply_job_timestamp_to_output_name=lambda *args: (None, None),
        _identify_frame_segments=lambda actual_end_frame: (
            identify_calls.append(actual_end_frame) or [(10, 14), (16, 29)]
        ),
        _extract_audio_segments=lambda segments, temp_audio_dir, **kwargs: (
            extract_calls.append((segments, temp_audio_dir))
            or (True, [str(tmp_path / "seg_0000.m4a"), str(tmp_path / "seg_0001.m4a")])
        ),
        _concatenate_audio_segments=lambda audio_files, temp_audio_dir: (
            concat_calls.append((audio_files, temp_audio_dir)) or str(rebuilt_audio)
        ),
        _write_video_only_output=lambda *args: True,
        _run_post_record_passes=lambda *args: None,
        _log_processing_summary=lambda *args: None,
        _auto_save_workspace_for_output=lambda *args: None,
        disable_virtualcam=lambda: None,
        processing_stopped_signal=SimpleNamespace(emit=lambda: None),
        file_type="image",
        start_time=0.0,
    )

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr(
        "app.processors.video_processor.misc_helpers.get_output_file_path",
        lambda *args, **kwargs: str(final_output),
    )
    monkeypatch.setattr(
        "app.processors.video_processor.layout_actions.enable_all_parameters_and_control_widget",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "app.processors.video_processor.video_control_actions.reset_media_buttons",
        lambda *args, **kwargs: None,
    )

    _patch_toast(monkeypatch)
    _bind_temp_recording(dummy)
    VideoProcessor._finalize_default_style_recording(dummy)

    assert identify_calls == [29]
    assert extract_calls and extract_calls[0][0] == [(10, 14), (16, 29)]
    assert concat_calls

    final_mux_call = ffmpeg_calls[-1]
    assert str(rebuilt_audio) in final_mux_call
    assert str(temp_file) in final_mux_call
    assert "-ss" not in final_mux_call
    # 30 written frames at 30 fps: the audio is padded so no frame is cut.
    assert "apad=whole_dur=1.000000" in final_mux_call
    assert final_mux_call[final_mux_call.index("-c:a") + 1] == "aac"
    assert dummy.temp_file == ""


def _make_finalize_default_style_recording_dummy(
    tmp_path,
    *,
    active_output_folder="",
    auto_save=False,
    total_skipped_frames=0,
):
    temp_file = tmp_path / "temp_output.mp4"
    temp_file.write_bytes(b"temp-video")
    dummy = SimpleNamespace(
        feeder_thread=None,
        frames_to_display=[],
        frame_queue=queue.Queue(),
        join_and_clear_threads=lambda: None,
        _clear_frames_to_display_and_profiles=lambda: None,
        _clear_frame_and_raw_queues=lambda: None,
        gpu_memory_update_timer=SimpleNamespace(stop=lambda: None),
        preroll_timer=SimpleNamespace(stop=lambda: None),
        stop_live_sound=lambda: None,
        _stop_recording_ffmpeg_input_stream=lambda: None,
        _join_detection_pipeline_thread=lambda: None,
        media_capture=None,
        recording_sp=None,
        recording=True,
        processing=True,
        is_processing_segments=False,
        next_frame_to_display=31,
        max_frame_number=100,
        frames_written=30,
        fps=30.0,
        play_start_time=0.0,
        play_end_time=0.0,
        total_skipped_frames=total_skipped_frames,
        tail_force_finalize_due_to_stall=False,
        consecutive_read_errors=0,
        _used_ffmpeg_cap=False,
        manual_dropped_skip_count=0,
        read_error_skip_count=0,
        temp_file=str(temp_file),
        media_path=str(tmp_path / "input.mkv"),
        stopped_by_error_limit=False,
        triggered_by_job_manager=False,
        processing_start_frame=10,
        last_displayed_frame=29,
        active_output_folder=active_output_folder,
        main_window=SimpleNamespace(
            control={
                "OutputMediaFolder": str(tmp_path / "fallback-output"),
                "AutoSaveWorkspaceToggle": auto_save,
                "OpenOutputToggle": False,
            }
        ),
        _apply_job_timestamp_to_output_name=lambda *args: (None, None),
        _identify_frame_segments=lambda *_args, **_kwargs: [(10, 29)],
        _extract_audio_segments=lambda *_args, **_kwargs: (True, []),
        _concatenate_audio_segments=lambda *_args, **_kwargs: None,
        _write_video_only_output=lambda *args: True,
        _run_post_record_passes=lambda *args: None,
        _log_processing_summary=lambda *args: None,
        disable_virtualcam=lambda: None,
        processing_stopped_signal=SimpleNamespace(emit=lambda: None),
        file_type="image",
        start_time=0.0,
    )

    def auto_save_workspace(final_file_path):
        return VideoProcessor._auto_save_workspace_for_output(dummy, final_file_path)

    dummy._auto_save_workspace_for_output = auto_save_workspace
    _bind_temp_recording(dummy)
    return dummy


@pytest.mark.parametrize("written", [True, False])
def test_a_recording_that_cannot_be_written_is_kept(tmp_path, monkeypatch, written):
    dummy = _make_finalize_default_style_recording_dummy(tmp_path)
    video = Path(dummy.temp_file)
    _bind_temp_recording(
        dummy,
        recording_recovery.RecordingJournal(
            video,
            media_path=dummy.media_path,
            output_path=str(tmp_path / "final.mp4"),
            start_time_sec=0,
            first_frame=10,
            fps=30,
        ),
    )
    messages: list[str] = []
    dummy._write_video_only_output = lambda *args: written
    dummy.main_window.display_messagebox_signal = SimpleNamespace(
        emit=lambda title, text, parent: messages.append(text)
    )

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("subprocess.run", fail)
    for name in (
        "layout_actions.enable_all_parameters_and_control_widget",
        "video_control_actions.reset_media_buttons",
    ):
        monkeypatch.setattr(
            f"app.processors.video_processor.{name}", lambda *args, **kwargs: None
        )
    _patch_toast(monkeypatch)
    VideoProcessor._finalize_default_style_recording(dummy)

    assert dummy.temp_file == "" and dummy._recording_journal is None
    assert video.exists() is not written
    assert recording_recovery.is_recoverable(video) is not written
    assert len(messages) == (0 if written else 1)
    assert all("next time VisoMaster starts" in text for text in messages)


def test_finalize_default_style_recording_uses_active_output_folder_for_output_and_autosave(
    tmp_path, monkeypatch
):
    resolved_output_folder = str(tmp_path / "clustered" / "Embedding A")
    dummy = _make_finalize_default_style_recording_dummy(
        tmp_path,
        active_output_folder=resolved_output_folder,
        auto_save=True,
    )
    ffmpeg_calls: list[list[str]] = []
    output_path_calls: list[dict] = []
    saved_workspaces: list[str] = []

    def fake_run(args, **kwargs):
        ffmpeg_calls.append(list(args))
        return _RunResult()

    def fake_get_output_file_path(media_path, output_folder, **kwargs):
        output_path_calls.append(
            {
                "media_path": media_path,
                "output_folder": output_folder,
                "kwargs": kwargs,
            }
        )
        return str(Path(output_folder) / "resolved_output.mp4")

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr(
        "app.processors.video_processor.misc_helpers.get_output_file_path",
        fake_get_output_file_path,
    )
    monkeypatch.setattr(
        "app.processors.video_processor.save_load_actions.save_current_workspace",
        lambda _main_window, json_path: saved_workspaces.append(json_path),
    )
    monkeypatch.setattr(
        "app.processors.video_processor.layout_actions.enable_all_parameters_and_control_widget",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "app.processors.video_processor.video_control_actions.reset_media_buttons",
        lambda *args, **kwargs: None,
    )

    _patch_toast(monkeypatch)
    VideoProcessor._finalize_default_style_recording(dummy)

    assert [call["output_folder"] for call in output_path_calls] == [
        resolved_output_folder,
    ]
    assert ffmpeg_calls[-1][-1] == str(
        Path(resolved_output_folder) / "resolved_output.mp4"
    )
    assert saved_workspaces == [
        str(Path(resolved_output_folder) / "resolved_output.mp4.json")
    ]


def test_finalize_default_style_recording_falls_back_to_output_media_folder_when_active_output_folder_empty(
    tmp_path, monkeypatch
):
    dummy = _make_finalize_default_style_recording_dummy(
        tmp_path,
        active_output_folder="",
        auto_save=False,
    )
    output_path_calls: list[str] = []

    def fake_run(args, **kwargs):
        return _RunResult()

    def fake_get_output_file_path(media_path, output_folder, **kwargs):
        output_path_calls.append(output_folder)
        return str(Path(output_folder) / "resolved_output.mp4")

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr(
        "app.processors.video_processor.misc_helpers.get_output_file_path",
        fake_get_output_file_path,
    )
    monkeypatch.setattr(
        "app.processors.video_processor.layout_actions.enable_all_parameters_and_control_widget",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "app.processors.video_processor.video_control_actions.reset_media_buttons",
        lambda *args, **kwargs: None,
    )

    _patch_toast(monkeypatch)
    VideoProcessor._finalize_default_style_recording(dummy)

    assert output_path_calls == [str(tmp_path / "fallback-output")]


def _patch_toast(monkeypatch):
    """The toast is a real Qt dialog, which a SimpleNamespace window cannot parent."""
    monkeypatch.setattr(
        "app.processors.video_processor.common_widget_actions.create_and_show_toast_message",
        lambda *args, **kwargs: None,
    )


def _make_finalize_segment_concatenation_dummy(
    tmp_path,
    *,
    auto_save=False,
    stopped_by_error_limit=False,
):
    segment_dir = tmp_path / "segments"
    segment_dir.mkdir()
    segment_file = segment_dir / "segment_000.mp4"
    segment_file.write_bytes(b"segment-video")
    q = queue.Queue()

    dummy = SimpleNamespace(
        recording_sp=None,
        current_segment_index=1,
        triggered_by_job_manager=False,
        processing=True,
        is_processing_segments=True,
        recording=False,
        temp_segment_files=[str(segment_file)],
        segment_temp_dir=str(segment_dir),
        segments_to_process=[(10, 20)],
        current_segment_end_frame=20,
        active_output_folder=str(tmp_path / "output"),
        media_path=str(tmp_path / "input.mkv"),
        stopped_by_error_limit=stopped_by_error_limit,
        consecutive_read_errors=0,
        total_skipped_frames=0,
        frame_queue=q,
        start_time=0.0,
        end_time=0.0,
        file_type="image",
        main_window=SimpleNamespace(
            control={
                "AutoSaveWorkspaceToggle": auto_save,
                "OpenOutputToggle": False,
            },
            display_messagebox_signal=SimpleNamespace(emit=lambda *args: None),
        ),
        _apply_job_timestamp_to_output_name=lambda *args: (None, None),
        _attempt_segment_video_only_fallback=lambda *args, **kwargs: False,
        _cleanup_temp_dir=lambda: setattr(dummy, "segment_temp_dir", None),
        _format_duration=lambda seconds: f"{seconds:.2f}s",
        _clear_frame_and_raw_queues=lambda: None,
        processing_stopped_signal=SimpleNamespace(emit=lambda: None),
    )
    dummy._auto_save_workspace_for_output = lambda final_file_path: (
        VideoProcessor._auto_save_workspace_for_output(dummy, final_file_path)
    )
    return dummy


def _patch_segment_finalize_dependencies(monkeypatch, saved_workspaces):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    _patch_toast(monkeypatch)
    monkeypatch.setattr(
        "app.processors.video_processor.layout_actions.enable_all_parameters_and_control_widget",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "app.processors.video_processor.video_control_actions.reset_media_buttons",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "app.processors.video_processor.save_load_actions.save_current_workspace",
        lambda _main_window, json_path: saved_workspaces.append(json_path),
    )


def test_finalize_segment_concatenation_autosaves_after_successful_concat(
    tmp_path, monkeypatch
):
    dummy = _make_finalize_segment_concatenation_dummy(tmp_path, auto_save=True)
    final_output = tmp_path / "output" / "final_output.mp4"
    saved_workspaces: list[str] = []

    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: _RunResult())
    monkeypatch.setattr(
        "app.processors.video_processor.misc_helpers.get_output_file_path",
        lambda *args, **kwargs: str(final_output),
    )
    _patch_segment_finalize_dependencies(monkeypatch, saved_workspaces)

    VideoProcessor.finalize_segment_concatenation(dummy)

    assert saved_workspaces == [f"{final_output}.json"]


def test_finalize_segment_concatenation_skips_autosave_when_disabled(
    tmp_path, monkeypatch
):
    dummy = _make_finalize_segment_concatenation_dummy(tmp_path, auto_save=False)
    saved_workspaces: list[str] = []

    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: _RunResult())
    monkeypatch.setattr(
        "app.processors.video_processor.misc_helpers.get_output_file_path",
        lambda *args, **kwargs: str(tmp_path / "output" / "final_output.mp4"),
    )
    _patch_segment_finalize_dependencies(monkeypatch, saved_workspaces)

    VideoProcessor.finalize_segment_concatenation(dummy)

    assert saved_workspaces == []


def test_finalize_segment_concatenation_skips_autosave_when_concat_fails(
    tmp_path, monkeypatch
):
    dummy = _make_finalize_segment_concatenation_dummy(tmp_path, auto_save=True)
    saved_workspaces: list[str] = []

    def fake_run(*args, **kwargs):
        raise RuntimeError("concat failed")

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr(
        "app.processors.video_processor.misc_helpers.get_output_file_path",
        lambda *args, **kwargs: str(tmp_path / "output" / "final_output.mp4"),
    )
    _patch_segment_finalize_dependencies(monkeypatch, saved_workspaces)

    VideoProcessor.finalize_segment_concatenation(dummy)

    assert saved_workspaces == []


def test_finalize_segment_concatenation_autosave_uses_incomplete_output_suffix(
    tmp_path, monkeypatch
):
    dummy = _make_finalize_segment_concatenation_dummy(
        tmp_path,
        auto_save=True,
        stopped_by_error_limit=True,
    )
    saved_workspaces: list[str] = []

    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: _RunResult())
    monkeypatch.setattr(
        "app.processors.video_processor.misc_helpers.get_output_file_path",
        lambda *args, **kwargs: str(tmp_path / "output" / "final_output.mp4"),
    )
    _patch_segment_finalize_dependencies(monkeypatch, saved_workspaces)

    VideoProcessor.finalize_segment_concatenation(dummy)

    assert saved_workspaces == [
        str(tmp_path / "output" / "final_output_incomplete.mp4.json")
    ]


@pytest.mark.parametrize(
    "start_times, seek, trim",
    [
        ((0.0, 0.0), 13.0, "atrim=start=13.000000"),
        ((1.421333, 1.4), 13.021333, "atrim=start=14.421333"),  # .ts recording
        ((0.521, 0.0), 13.521, "atrim=start=13.521000"),  # picture later than sound
        (None, 13.0, None),
    ],
)
def test_live_sound_starts_at_the_requested_time(monkeypatch, start_times, seek, trim):
    # Alone, ffplay's -ss starts at the key frame before the requested time.
    monkeypatch.setattr(
        "app.helpers.miscellaneous.probe_video_start_times", lambda _: start_times
    )
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.media_path = "clip.mp4"
    processor.main_window = SimpleNamespace(
        control={"LiveSoundVolumeDecimalSlider": 1.0}
    )

    args = processor._live_sound_args(13.0, 1.25)

    assert float(args[args.index("-ss") + 1]) == pytest.approx(seek)
    filters = args[args.index("-af") + 1].split(",")
    assert filters == [*([trim] if trim else []), "volume=1.0", "atempo=1.25"]


def test_live_sound_from_the_beginning_is_not_trimmed(monkeypatch):
    monkeypatch.setattr(
        "app.helpers.miscellaneous.probe_video_start_times", lambda _: (0.0, 0.0)
    )
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.media_path = "clip.mp4"
    processor.main_window = SimpleNamespace(
        control={"LiveSoundVolumeDecimalSlider": 1.0}
    )

    args = processor._live_sound_args(0.0, 1.0)

    assert "atrim" not in args[args.index("-af") + 1]


def test_start_times_are_probed_once_per_file(tmp_path, monkeypatch):
    calls = []

    def run(args, **_):
        calls.append(args)
        return _RunResult(
            stdout='{"streams":[{"start_time":"1.421333"}],'
            '"format":{"start_time":"1.400000"}}'
        )

    monkeypatch.setattr("app.helpers.miscellaneous.subprocess.run", run)
    clip = tmp_path / "clip.ts"
    clip.write_bytes(b"x")

    for _ in range(2):
        assert misc_helpers.probe_video_start_times(str(clip)) == (1.421333, 1.4)
    assert len(calls) == 1
    assert misc_helpers.probe_video_start_times(str(tmp_path / "missing.ts")) is None


def test_start_times_are_unknown_when_ffprobe_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "app.helpers.miscellaneous.subprocess.run",
        lambda *_, **__: _RunResult(returncode=1),
    )
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")

    assert misc_helpers.probe_video_start_times(str(clip)) is None


def test_live_sound_at_a_segment_does_not_move_the_preview(monkeypatch):
    monkeypatch.setattr(misc_helpers, "capture_get_prop", lambda *_a: 24.0)
    monkeypatch.setattr(misc_helpers, "probe_video_start_times", lambda _p: (0.0, 0.0))
    commands = []
    monkeypatch.setattr(
        "app.processors.video_processor.subprocess.Popen",
        lambda args, **_kw: commands.append(args) or object(),
    )
    processor = VideoProcessor.__new__(VideoProcessor)
    processor.main_window = SimpleNamespace(
        control={
            "LiveSoundVolumeDecimalSlider": 1.0,
            "VideoPlaybackCustomFpsToggle": False,
        }
    )
    processor.media_capture = object()
    processor.media_path = "clip.mp4"
    processor.ffplay_sound_sp = None
    processor.recording = False
    processor.fps = 24.0
    processor._used_ffmpeg_cap = False
    processor._preview_fps_cap_active = False
    # Where playback started; it must not be used for the next segments.
    processor.live_sound_seek_time = 2.0
    processor.current_frame_number = 312
    processor.next_frame_to_display = 300

    processor.start_live_sound(at_frame=300)

    assert commands[0][commands[0].index("-ss") + 1] == "12.500000"
    assert processor._audio_sync_anchor_fn == 300
    assert processor.current_frame_number == 312
    assert processor.next_frame_to_display == 300
