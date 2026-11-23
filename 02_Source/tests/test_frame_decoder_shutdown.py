from threading import Event

import numpy as np

from nova_layer.app.frame_decode_service import FrameDecodeService


def test_shutdown_suppresses_queued_frame_and_future_requests(tmp_path, qapp):
    calls, frames = [], []

    class Reader:
        def read_frame(self, path, frame):
            calls.append(frame)
            return np.zeros((8, 8, 3), np.uint8)

    service = FrameDecodeService(Reader(), prefetch_count=0)
    service.frame_ready.connect(lambda number, image: frames.append(number))
    service.request(tmp_path / "source.mov", 0)
    assert service.shutdown(timeout_ms=5000)
    qapp.processEvents()
    service.request(tmp_path / "source.mov", 1)
    assert calls == [0]
    assert frames == []
    assert service.shutdown()


def test_shutdown_timeout_keeps_decoder_alive_until_worker_finishes(tmp_path, qtbot, qapp):
    entered, release = Event(), Event()

    class Reader:
        def read_frame(self, path, frame):
            entered.set()
            assert release.wait(5)
            return np.zeros((8, 8, 3), np.uint8)

    service = FrameDecodeService(Reader(), prefetch_count=0)
    try:
        service.request(tmp_path / "source.mov", 0)
        qtbot.waitUntil(entered.is_set, timeout=5000)
        assert not service.shutdown(timeout_ms=0)
        release.set()
        assert service.shutdown(timeout_ms=5000)
        qapp.processEvents()
        assert not service._active_workers
    finally:
        release.set()
        assert service.shutdown()


def test_controller_closes_pose_only_after_jobs_drain(qapp, monkeypatch):
    from types import SimpleNamespace

    from nova_layer.app.project_controller import ProjectController

    closed = []
    controller = ProjectController(
        skeleton_detection=SimpleNamespace(close=lambda: closed.append(True))
    )
    original = controller._jobs.shutdown
    monkeypatch.setattr(controller._jobs, "shutdown", lambda **kwargs: False)
    assert controller.shutdown(timeout_ms=0) is False
    assert closed == []
    monkeypatch.setattr(controller._jobs, "shutdown", original)
    assert controller.shutdown()
    assert closed == [True]


def test_controller_reaps_retired_decoder_after_worker_drains(tmp_path, qtbot, qapp):
    from nova_layer.app.project_controller import ProjectController

    entered, release = Event(), Event()
    delivered: list[int] = []

    class BlockingReader:
        def read_frame(self, path, frame):
            del path
            entered.set()
            assert release.wait(5)
            return np.full((8, 8, 3), frame, np.uint8)

    class FastReader:
        def read_frame(self, path, frame):
            del path
            return np.full((8, 8, 3), frame, np.uint8)

    controller = ProjectController(media_reader=BlockingReader())
    controller.frame_ready.connect(lambda number, _image: delivered.append(number))
    retired = controller._frame_decoder
    try:
        retired.request(tmp_path / "old.mov", 7)
        qtbot.waitUntil(entered.is_set, timeout=5000)

        controller._activate_media_reader(FastReader())

        assert retired in controller._retired_decoders
        assert controller._retired_decoder_reap_timer.isActive()
        qapp.processEvents()
        assert retired in controller._retired_decoders

        release.set()
        qtbot.waitUntil(
            lambda: retired not in controller._retired_decoders,
            timeout=5000,
        )
        assert not controller._retired_decoder_reap_timer.isActive()
        assert retired.cache_count == 0
        assert delivered == []
    finally:
        release.set()
        assert controller.shutdown()


def test_controller_reaps_only_drained_decoder_until_all_retired_workers_finish(
    tmp_path, qtbot, qapp
):
    from nova_layer.app.project_controller import ProjectController

    first_entered, first_release = Event(), Event()
    second_entered, second_release = Event(), Event()

    class FirstBlockingReader:
        def read_frame(self, path, frame):
            del path
            first_entered.set()
            assert first_release.wait(5)
            return np.full((8, 8, 3), frame, np.uint8)

    class SecondBlockingReader:
        def read_frame(self, path, frame):
            del path
            second_entered.set()
            assert second_release.wait(5)
            return np.full((8, 8, 3), frame, np.uint8)

    class FastReader:
        def read_frame(self, path, frame):
            del path
            return np.full((8, 8, 3), frame, np.uint8)

    controller = ProjectController(media_reader=FirstBlockingReader())
    first = controller._frame_decoder
    first.put_cached(
        tmp_path / "first.mov",
        0,
        np.ones((8, 8, 3), np.uint8),
    )
    try:
        first.request(tmp_path / "first.mov", 7)
        qtbot.waitUntil(first_entered.is_set, timeout=5000)
        controller._activate_media_reader(SecondBlockingReader())

        second = controller._frame_decoder
        second.put_cached(
            tmp_path / "second.mov",
            0,
            np.ones((8, 8, 3), np.uint8),
        )
        second.request(tmp_path / "second.mov", 8)
        qtbot.waitUntil(second_entered.is_set, timeout=5000)
        controller._activate_media_reader(FastReader())

        assert controller._retired_decoders == [first, second]
        assert controller._retired_decoder_reap_timer.isActive()
        assert first.cache_count == 1
        assert second.cache_count == 1

        first_release.set()
        qtbot.waitUntil(
            lambda: first not in controller._retired_decoders,
            timeout=5000,
        )

        assert first.cache_count == 0
        assert controller._retired_decoders == [second]
        assert second.cache_count == 1
        assert controller._retired_decoder_reap_timer.isActive()

        second_release.set()
        qtbot.waitUntil(
            lambda: not controller._retired_decoders,
            timeout=5000,
        )

        assert second.cache_count == 0
        assert not controller._retired_decoder_reap_timer.isActive()
    finally:
        first_release.set()
        second_release.set()
        assert controller.shutdown()


def test_controller_retires_idle_decoder_immediately(tmp_path, qapp):
    from nova_layer.app.project_controller import ProjectController

    class Reader:
        def read_frame(self, path, frame):
            del path
            return np.full((8, 8, 3), frame, np.uint8)

    controller = ProjectController(media_reader=Reader())
    retired = controller._frame_decoder
    retired.put_cached(
        tmp_path / "idle.mov",
        0,
        np.ones((8, 8, 3), np.uint8),
    )
    try:
        assert retired.cache_count == 1

        controller._activate_media_reader(Reader())

        assert retired.cache_count == 0
        assert retired not in controller._retired_decoders
        assert not controller._retired_decoder_reap_timer.isActive()
    finally:
        assert controller.shutdown()


def test_controller_shutdown_succeeds_after_pending_retired_decoder_drains(
    tmp_path, qtbot, qapp
):
    from nova_layer.app.project_controller import ProjectController

    entered, release = Event(), Event()

    class BlockingReader:
        def read_frame(self, path, frame):
            del path
            entered.set()
            assert release.wait(5)
            return np.full((8, 8, 3), frame, np.uint8)

    class FastReader:
        def read_frame(self, path, frame):
            del path
            return np.full((8, 8, 3), frame, np.uint8)

    controller = ProjectController(media_reader=BlockingReader())
    retired = controller._frame_decoder
    try:
        retired.request(tmp_path / "old.mov", 7)
        qtbot.waitUntil(entered.is_set, timeout=5000)
        controller._activate_media_reader(FastReader())

        assert controller.shutdown(timeout_ms=0) is False
        assert retired in controller._retired_decoders
        assert controller._retired_decoder_reap_timer.isActive()

        release.set()
        assert controller.shutdown(timeout_ms=5000) is True

        assert retired.cache_count == 0
        assert not controller._retired_decoders
        assert not controller._retired_decoder_reap_timer.isActive()
    finally:
        release.set()
        assert controller.shutdown()
