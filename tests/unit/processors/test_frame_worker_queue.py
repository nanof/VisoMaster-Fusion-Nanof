"""Every item taken from the frame queue is reported as done."""

import queue
import threading
from types import SimpleNamespace

import pytest

from app.helpers.hair_mask_smoother import HairMaskSmoother
from app.processors.workers.frame_worker import FrameWorker


@pytest.mark.parametrize("fails", [False, True])
def test_nothing_is_pending_once_the_workers_have_exited(fails):
    frame_queue: queue.Queue = queue.Queue()
    processed = []

    def process():
        processed.append(worker.frame_number)
        if fails:
            raise RuntimeError("frame failed")

    worker = SimpleNamespace(
        is_pool_worker=True,
        stop_event=threading.Event(),
        frame_queue=frame_queue,
        name="worker",
        video_processor=SimpleNamespace(hair_mask_smoother=HairMaskSmoother()),
        process_and_emit_task=process,
        frame_number=-1,
        _hair_frame=None,
    )
    frame_queue.put((3, None, {}, {}, None, None, None, None))
    frame_queue.put(None)
    FrameWorker.run(worker)
    assert processed == [3]
    assert frame_queue.unfinished_tasks == 0
