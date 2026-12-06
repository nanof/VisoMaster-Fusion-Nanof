"""CUDA ORT arena shrink is charged once per session per request."""

from app.processors.ort_arena_shrink import OrtArenaShrink


class _Session:
    def __init__(self) -> None:
        self.calls: list[object] = []

    def run_with_iobinding(self, io_binding, run_options=None):
        self.calls.append(run_options)


def _run(shrink: OrtArenaShrink, session: _Session, *, enabled: bool = True) -> None:
    options = shrink.take_options(
        session,
        gpu_id=0,
        make_options=lambda gpu_id: f"gpu:{gpu_id}",
    )
    if options is None:
        session.run_with_iobinding("io")
    else:
        session.run_with_iobinding("io", options)


def test_shrink_is_a_noop_unless_enabled():
    shrink = OrtArenaShrink()
    shrink.request(enabled=False)
    assert shrink.generation == 0


def test_shrink_options_are_passed_once_per_session_per_request():
    shrink = OrtArenaShrink()
    session = _Session()
    other = _Session()

    _run(shrink, session)
    assert session.calls == [None]

    shrink.request(enabled=True)
    _run(shrink, session)
    _run(shrink, session)
    _run(shrink, other)

    assert session.calls[1] == "gpu:0"
    assert session.calls[2] is None
    assert other.calls[0] == "gpu:0"

    shrink.request(enabled=True)
    _run(shrink, session)
    assert session.calls[3] == "gpu:0"
