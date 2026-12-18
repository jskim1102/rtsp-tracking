"""item 13: 시간 공백·장면 변경 뒤에는 tracker session 을 새로 시작해야 한다.

실제 StreamManager · TrackerRunner(프로세스 미기동) · _SessionRouter · TrackGallery 를 쓰고
캡처와 tracker adapter 만 가짜로 둔다. 모델·RTSP·스레드는 띄우지 않는다.
옛 session 을 이어 쓰면 첫 프레임 is_new 가 다시 나오지 않고, session 만 새로 만들고
갤러리를 안 비우면 같은 (camera, track_id) 키에 새 사람이 숨는다 — 둘 다 new_track 이 빠진다.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import app.database as database
import app.ipcam as ipcam
import app.streaming.capture as capture_mod
import app.streaming.manager as manager_mod
from app.inference import InferenceResult
from app.streaming.capture import VideoCaptureThread
from app.streaming.manager import StreamManager
from app.tracking.base import Track
from app.tracking.gallery import TrackGallery
from app.tracking.runner import TrackerRunner, _SessionRouter

SID = "cam-a"
SMALL = (12, 16, 3)


class _GhostSession:
    """session 마다 ID 를 1 부터 매긴다 (실제 adapter 들처럼 새 session = 새 번호)."""

    def __init__(self, camera_id: str) -> None:
        self.camera_id = camera_id
        self.updates = 0
        self.closed = False

    def update(self, frame, ts):
        self.updates += 1
        return [
            Track(
                track_id=1,
                bbox=(0, 0, 4, 4),
                polygon=None,
                score=0.9,
                is_new=self.updates == 1,
            )
        ]

    def reset(self) -> None:
        self.updates = 0

    def close(self) -> None:
        self.closed = True

    def acknowledge_new_tracks(self, track_ids) -> None:
        pass


class _Adapter:
    name = "fake"
    capabilities: dict = {}

    def __init__(self) -> None:
        self.created: list[_GhostSession] = []

    def create_session(self, camera_id, config):
        session = _GhostSession(camera_id)
        self.created.append(session)
        return session


class _FakeCapture:
    """VideoCaptureThread 대역 — 스레드 없이 ref-count 와 frame 콜백만 흉내 낸다."""

    def __init__(self, source_id, source, *, frame_callback=None, inference_interval=0.0):
        self.source_id = source_id
        self.source = source
        self._frame_cb = frame_callback
        self._ref = 0
        self._running = False
        self._dead = False

    def acquire_viewer(self):
        self._ref += 1

    def _ensure_running(self):
        if self._dead:
            return False
        if self._ref > 0:
            self._running = True
        return self._running

    def adopt_viewers(self, n):
        self._ref = max(0, n)

    def release_viewer(self):
        self._ref = max(0, self._ref - 1)
        if self._ref == 0:
            self._running = False
        return None

    def force_stop(self):
        self._dead = True
        self._running = False

    @property
    def is_running(self):
        return self._running

    @property
    def ref_count(self):
        return self._ref

    def set_inference_interval(self, interval):
        pass

    @property
    def source_fps(self):
        return 30.0

    def emit(self, frame, ts):
        if self._running:
            self._frame_cb(self.source_id, frame, ts)


class _Pipeline:
    """manager → runner pending → (child 대신) router → manager 결과 기록을 동기로 돌린다."""

    def __init__(self, monkeypatch, tmp_path, capture_cls=_FakeCapture) -> None:
        monkeypatch.setattr(manager_mod, "VideoCaptureThread", capture_cls)
        self.adapter = _Adapter()
        self.manager = StreamManager()
        self.manager._worker = TrackerRunner(adapter_factory=lambda _cfg: self.adapter)
        self.manager._gallery = TrackGallery(tmp_path)
        self.router = _SessionRouter(self.adapter, {})
        self.ts = 0.0

    def pump(self) -> None:
        runner = self.manager._worker
        while runner._pending:
            _, envelope = runner._pending.popitem(last=False)
            result = self.router.process(envelope.request, generation=envelope.generation)
            self.manager._record_results([result])

    def frame(self, shape=SMALL) -> None:
        self.ts += 1.0
        self.manager._captures[SID].emit(np.zeros(shape, dtype=np.uint8), self.ts)
        self.pump()

    def events(self) -> list[dict]:
        return self.manager.drain_tracker_events(SID)


def _new_track_ids(events):
    return [event["track_id"] for event in events if event["type"] == "new_track"]


def _assert_fresh_session(p: _Pipeline, first: _GhostSession, reason: str) -> None:
    assert len(p.adapter.created) == 2, "옛 tracker session 을 그대로 이어 썼다"
    assert first.closed is True
    events = p.events()
    assert events[0] == {"type": "tracker_reset", "camera_id": SID, "reason": reason}
    assert _new_track_ids(events) == [1], "새 session 의 첫 트랙이 갤러리에 안 올라왔다"


def _start_with_one_track(p: _Pipeline, source="rtsp://a", shape=SMALL) -> _GhostSession:
    assert p.manager.start_capture(SID, source) is True
    p.frame(shape)
    assert _new_track_ids(p.events()) == [1]
    return p.adapter.created[0]


# ── 뷰어 0 으로 캡처가 멈출 때 (manager.stop_capture) ──────────────────


def test_dupid_viewers_drop_to_zero_restarts_tracker_session(monkeypatch, tmp_path):
    p = _Pipeline(monkeypatch, tmp_path)
    first = _start_with_one_track(p)

    p.manager.stop_capture(SID)          # 마지막 뷰어 해제 → 캡처 멈춤
    assert p.manager.start_capture(SID, "rtsp://a") is True
    p.frame()

    _assert_fresh_session(p, first, "capture_stopped")


def test_dupid_viewer_left_but_others_remain_keeps_tracker_session(monkeypatch, tmp_path):
    p = _Pipeline(monkeypatch, tmp_path)
    first = _start_with_one_track(p)
    assert p.manager.start_capture(SID, "rtsp://a") is True   # 뷰어 2명

    p.manager.stop_capture(SID)          # 1명 남음 — 캡처는 계속 돈다
    p.frame()

    assert p.adapter.created == [first]
    assert first.closed is False
    assert p.events() == []


# ── URL 교체, 종횡비가 같아 해상도 fence 를 통과하는 경우 (replace_source) ──


def test_dupid_url_change_with_same_aspect_restarts_tracker_session(monkeypatch, tmp_path):
    p = _Pipeline(monkeypatch, tmp_path)
    first = _start_with_one_track(p, "rtsp://old", shape=(1080, 1920, 3))

    assert p.manager.replace_source(SID, "rtsp://new") is True
    p.frame((720, 1280, 3))              # 축소 뒤 둘 다 315x560 → resolution_changed 없음

    assert p.router.resolutions[SID] == (315, 560)
    _assert_fresh_session(p, first, "source_changed")


# ── 추론 OFF → ON ───────────────────────────────────────────────────────


def test_dupid_global_inference_off_on_restarts_tracker_session(monkeypatch, tmp_path):
    p = _Pipeline(monkeypatch, tmp_path)
    first = _start_with_one_track(p)

    p.manager.set_inference_enabled(False)
    p.frame()                            # OFF 동안은 제출 안 됨
    p.manager.set_inference_enabled(True)
    p.frame()

    _assert_fresh_session(p, first, "inference_resumed")


def test_dupid_global_inference_on_while_already_on_keeps_tracker_session(
    monkeypatch, tmp_path
):
    p = _Pipeline(monkeypatch, tmp_path)
    first = _start_with_one_track(p)

    p.manager.set_inference_enabled(True)    # 이미 ON — 공백 없음
    p.frame()

    assert p.adapter.created == [first]
    assert p.events() == []


def test_dupid_camera_inference_off_on_restarts_tracker_session(monkeypatch, tmp_path):
    p = _Pipeline(monkeypatch, tmp_path)
    first = _start_with_one_track(p)

    p.manager.set_source_inference_enabled(SID, False)
    p.frame()
    p.manager.set_source_inference_enabled(SID, True)
    p.frame()

    _assert_fresh_session(p, first, "inference_resumed")


# ── 디코더 재연결 (capture._reconnect_capture) ──────────────────────────


class _SyncCapture(VideoCaptureThread):
    """실제 캡처 루프를 테스트 스레드에서 돌리려고 기동만 스레드 없이 한다."""

    def _ensure_running(self):
        with self._lock:
            if self._dead or self._ref_count <= 0:
                return self._running
            self._running = True
            self._generation += 1
        return True


class _ScriptedDecoder:
    """frames 장을 낸 뒤 read 가 계속 실패한다(stall). read 마다 앞 제출분을 처리한다."""

    def __init__(self, clock, frames, before_read, stop_after=None):
        self.clock = clock
        self.frames = frames
        self.before_read = before_read
        self.stop_after = stop_after
        self.released = False

    def isOpened(self):
        return True

    def grab(self):
        return False

    def read(self):
        self.before_read()
        if self.frames > 0:
            self.frames -= 1
            self.clock[0] += 0.1
            return True, np.zeros(SMALL, dtype=np.uint8)
        if self.stop_after is not None:
            self.stop_after._running = False
        self.clock[0] += 1.0
        return False, None

    def get(self, _prop):
        return 0.0

    def release(self):
        self.released = True


def test_dupid_decoder_reconnect_restarts_tracker_session(monkeypatch, tmp_path):
    clock = [1000.0]
    monkeypatch.setattr(capture_mod.time, "time", lambda: clock[0])
    monkeypatch.setattr(capture_mod.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        capture_mod.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    )
    p = _Pipeline(monkeypatch, tmp_path, capture_cls=_SyncCapture)
    assert p.manager.start_capture(SID, "rtsp://fake") is True
    cap = p.manager._captures[SID]
    cap.set_inference_interval(0.0)      # 매 프레임 제출
    stalled = _ScriptedDecoder(clock, frames=1, before_read=p.pump)
    recovered = _ScriptedDecoder(clock, frames=1, before_read=p.pump, stop_after=cap)
    decoders = [stalled, recovered]
    monkeypatch.setattr(cap, "_open_capture", lambda: decoders.pop(0))

    cap._capture_loop(cap._generation)   # 1장 → 5초 stall → 재연결 → 1장 → 종료
    p.pump()

    assert decoders == [] and stalled.released is True
    first = p.adapter.created[0]
    _assert_fresh_session_after_first_drain(p, first)
    assert first.updates == 1            # 재연결 뒤 프레임은 옛 session 에 안 들어갔다


def _assert_fresh_session_after_first_drain(p: _Pipeline, first: _GhostSession) -> None:
    assert len(p.adapter.created) == 2, "재연결 뒤에도 옛 tracker session 을 이어 썼다"
    assert first.closed is True
    events = p.events()
    reset_at = events.index(
        {"type": "tracker_reset", "camera_id": SID, "reason": "decoder_reconnected"}
    )
    assert _new_track_ids(events[reset_at:]) == [1]


def test_dupid_superseded_reconnect_does_not_reset_tracker_session(monkeypatch):
    """재연결 중 세대가 바뀌어 새 decoder 를 버리면 reset hook 도 부르지 않는다."""
    monkeypatch.setattr(capture_mod.time, "sleep", lambda _seconds: None)
    t = VideoCaptureThread("src", "rtsp://fake")
    t._generation = 1
    t._running = True
    calls = []
    t.on_reconnect = calls.append
    old = _ScriptedDecoder([0.0], frames=0, before_read=lambda: None)
    new = _ScriptedDecoder([0.0], frames=0, before_read=lambda: None)

    def superseding_open():
        t._generation = 2
        return new

    monkeypatch.setattr(t, "_open_capture", superseding_open)

    assert t._reconnect_capture(old, 1) is None
    assert calls == []
    assert new.released is True


# ── 멈춘 캡처의 늦은 read() (F5) ────────────────────────────────────────


class _LateReadDecoder:
    """첫 read 는 바로 낸다. 둘째 read (block_in="get" 이면 둘째 PTS 조회) 가 막힌 사이 캡처가
    멈추고(on_block), 그 뒤 늦게 한 장을 낸다."""

    def __init__(self, clock, before_read, on_block, block_in="read"):
        self.clock = clock
        self.before_read = before_read
        self.on_block = on_block
        self.block_in = block_in
        self.reads = 0
        self.gets = 0

    def isOpened(self):
        return True

    def grab(self):
        return True

    def read(self):
        self.before_read()
        self.reads += 1
        self.clock[0] += 0.1
        if self.reads == 2 and self.block_in == "read":
            self.on_block()
        if self.reads > 2:
            raise AssertionError("멈춘 캡처가 계속 read 했다")
        return True, np.zeros(SMALL, dtype=np.uint8)

    def get(self, _prop):
        self.gets += 1
        if self.gets == 2 and self.block_in == "get":
            self.on_block()              # T-N1: 검사 뒤의 PTS 조회가 막힌 경우
        return 100.0 * self.reads

    def release(self):
        pass


@pytest.mark.parametrize("block_in", ["read", "get"])
@pytest.mark.parametrize("stop", ["last_viewer_left", "url_replaced"])
def test_dupid_late_read_after_capture_stop_never_reaches_tracker(
    monkeypatch, tmp_path, stop, block_in
):
    clock = [1000.0]
    monkeypatch.setattr(capture_mod.time, "time", lambda: clock[0])
    monkeypatch.setattr(capture_mod.time, "monotonic", lambda: clock[0])
    p = _Pipeline(monkeypatch, tmp_path, capture_cls=_SyncCapture)
    assert p.manager.start_capture(SID, "rtsp://old") is True
    cap = p.manager._captures[SID]
    cap.set_inference_interval(0.0)

    pts_at_stop = []

    def stop_while_read_blocks():
        if stop == "last_viewer_left":
            p.manager.stop_capture(SID)              # join(5s) 를 넘긴 read 와 같은 상태
        else:
            p.manager.replace_source(SID, "rtsp://new")  # force_stop join(3s) 을 넘긴 read
        pts_at_stop.append(cap._last_pts_msec)

    decoder = _LateReadDecoder(
        clock, before_read=p.pump, on_block=stop_while_read_blocks, block_in=block_in
    )
    monkeypatch.setattr(cap, "_open_capture", lambda: decoder)

    cap._capture_loop(cap._generation)
    p.pump()

    assert p.adapter.created[0].updates == 1
    assert len(p.adapter.created) == 1, "멈춘 캡처의 늦은 프레임이 리셋된 새 session 에 들어갔다"
    assert [cap._last_pts_msec] == pts_at_stop, "버린 프레임이 다음 기동이 쓸 PTS 기준을 옮겼다"


# ── URL 교체 중 옛 캡처 종료를 기다리는 사이 붙은 뷰어 (F6) ──────────────


class _SlowStopCapture(_FakeCapture):
    """force_stop 의 join 대기 동안 일이 일어나게 한다."""

    during_force_stop = None

    def force_stop(self):
        hook, self.during_force_stop = self.during_force_stop, None
        if hook is not None:
            hook()
        super().force_stop()


def test_dupid_viewer_joining_during_url_replace_never_feeds_old_session(monkeypatch, tmp_path):
    p = _Pipeline(monkeypatch, tmp_path, capture_cls=_SlowStopCapture)
    first = _start_with_one_track(p, "rtsp://old")
    attached_to = []

    def viewer_joins_while_old_capture_joins():
        assert p.manager.start_capture(SID, "rtsp://new") is True
        attached_to.append(p.manager._captures[SID].source)
        p.frame()                        # 새 URL 의 프레임

    p.manager._captures[SID].during_force_stop = viewer_joins_while_old_capture_joins
    assert p.manager.replace_source(SID, "rtsp://new") is True
    p.frame()

    assert attached_to == ["rtsp://new"], "교체 중 붙은 뷰어가 새 캡처를 받지 못했다"
    assert first.updates == 1, "새 URL 프레임이 옛 tracker session 에 들어갔다"
    _assert_fresh_session(p, first, "source_changed")


# ── 세대 검사와 갤러리 저장 사이의 리셋 (F7) ─────────────────────────────


def _person_result(generation, pixel, ts, track_id=1):
    return InferenceResult(
        source_id=SID,
        timestamp=ts,
        request_id=int(ts),
        tracker_generation=generation,
        tracks=[
            Track(track_id=track_id, bbox=(0, 0, 4, 4), polygon=None, score=0.9, is_new=True)
        ],
        new_track_crops={track_id: np.full((4, 4, 3), pixel, dtype=np.uint8)},
    )


def test_dupid_reset_between_generation_check_and_gallery_save_keeps_new_person(
    monkeypatch, tmp_path
):
    p = _Pipeline(monkeypatch, tmp_path)
    assert p.manager.start_capture(SID, "rtsp://old") is True
    runner = p.manager._worker
    old_generation = runner._current_generation_locked(SID)
    gallery = p.manager._gallery
    save = gallery.observe_with_ack
    reset_done = threading.Event()
    resetter = threading.Thread(
        target=lambda: (p.manager.stop_capture(SID), reset_done.set())
    )

    def save_after_a_concurrent_reset(result):
        if not resetter.is_alive() and not reset_done.is_set():
            resetter.start()             # 세대 검사는 이미 지났다 — 이 사이 리셋이 끼어든다
            reset_done.wait(timeout=0.5)
        return save(result)

    monkeypatch.setattr(gallery, "observe_with_ack", save_after_a_concurrent_reset)
    p.manager._record_results([_person_result(old_generation, 11, 1.0)])
    resetter.join(timeout=5.0)
    assert reset_done.is_set()

    new_generation = runner._current_generation_locked(SID)
    assert new_generation != old_generation
    assert p.manager.start_capture(SID, "rtsp://old") is True
    p.manager._record_results([_person_result(new_generation, 222, 2.0)])

    events = p.events()
    assert _new_track_ids(events[events.index(
        {"type": "tracker_reset", "camera_id": SID, "reason": "capture_stopped"}
    ):]) == [1], "새 사람이 옛 사진 뒤에 숨어 new_track 이 빠졌다"
    path = gallery.thumbnail(1, SID)
    assert path is not None and int(cv2.imread(str(path))[0, 0, 0]) == 222


# ── 같은 카메라를 보는 WS 둘 다 tracker_reset 을 받는다 (F8) ──────────────


def test_dupid_every_reader_of_a_camera_gets_tracker_reset(monkeypatch, tmp_path):
    p = _Pipeline(monkeypatch, tmp_path)
    first = _start_with_one_track(p)
    viewer_a = p.manager.open_tracker_event_cursor(SID)
    viewer_b = p.manager.open_tracker_event_cursor(SID)

    p.manager._on_decoder_reconnected(SID)
    p.frame()

    reset = {"type": "tracker_reset", "camera_id": SID, "reason": "decoder_reconnected"}
    for cursor in (viewer_a, viewer_b):
        events = p.manager.drain_tracker_events(SID, cursor)
        assert events[0] == reset
        assert _new_track_ids(events) == [1]
        assert p.manager.drain_tracker_events(SID, cursor) == []
    assert first.closed is True


def _camera_ws_client(monkeypatch, p: _Pipeline):
    """카메라 "north" 하나가 등록된 ipcam 라우터 — WS 가 p.manager 를 쓴다."""

    class _Query:
        def filter(self, *args, **kwargs):
            return self

        def first(self):
            return SimpleNamespace(stream_key="north", rtsp_url="rtsp://camera/live")

    class _Session:
        def query(self, *args, **kwargs):
            return _Query()

        def close(self):
            return None

    monkeypatch.setattr(database, "SessionLocal", _Session)
    monkeypatch.setattr(ipcam, "stream_manager", p.manager)
    app = FastAPI()
    app.include_router(ipcam.router)
    return TestClient(app), ipcam._source_id("north")


def test_dupid_two_camera_websockets_both_receive_tracker_reset(monkeypatch, tmp_path):
    p = _Pipeline(monkeypatch, tmp_path)
    client, sid = _camera_ws_client(monkeypatch, p)

    with client.websocket_connect("/api/ipcams/north/ws") as ws_a, client.websocket_connect(
        "/api/ipcams/north/ws"
    ) as ws_b:
        deadline = time.monotonic() + 5.0
        while p.manager._captures[sid].ref_count < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.2)                  # 두 연결 모두 폴링 루프에 들어간다
        p.manager._on_decoder_reconnected(sid)
        time.sleep(0.3)                  # 첫 연결이 꺼내 가도 둘째 연결 몫이 남아야 한다
        p.manager._results_lock.acquire()
        try:
            p.manager._latest_results[sid] = InferenceResult(source_id=sid, timestamp=9.0)
        finally:
            p.manager._results_lock.release()
        received = [ws_a.receive_json()["type"], ws_b.receive_json()["type"]]

    assert received == ["tracker_reset", "tracker_reset"]


# ── 뷰어가 남은 채 캡처 루프가 스스로 끝난 뒤 다음 뷰어가 다시 띄울 때 (L9 와 같은 경로) ──


class _DyingDecoder:
    """frames 장을 낸 뒤 스스로 닫힌다 (RTSP 끊김으로 루프가 끝난 경우)."""

    def __init__(self, clock, frames):
        self.clock = clock
        self.frames = frames

    def isOpened(self):
        return self.frames > 0

    def grab(self):
        return True

    def read(self):
        self.frames -= 1
        self.clock[0] += 0.1
        return True, np.zeros(SMALL, dtype=np.uint8)

    def get(self, _prop):
        return 0.0

    def release(self):
        pass


def test_dupid_capture_loop_restart_after_it_ended_by_itself_restarts_tracker_session(
    monkeypatch, tmp_path
):
    clock = [1000.0]
    monkeypatch.setattr(capture_mod.time, "time", lambda: clock[0])
    monkeypatch.setattr(capture_mod.time, "monotonic", lambda: clock[0])
    p = _Pipeline(monkeypatch, tmp_path, capture_cls=_SyncCapture)
    assert p.manager.start_capture(SID, "rtsp://a") is True          # 뷰어 A 는 계속 붙어 있다
    cap = p.manager._captures[SID]
    cap.set_inference_interval(0.0)
    decoders = [_DyingDecoder(clock, 1), _DyingDecoder(clock, 1)]
    monkeypatch.setattr(cap, "_open_capture", lambda: decoders.pop(0))
    cap._capture_loop(cap._generation)
    p.pump()
    first = p.adapter.created[0]
    assert _new_track_ids(p.events()) == [1]
    assert cap.is_running is False and cap.ref_count == 1

    clock[0] += 600.0                                                 # 아무도 다시 띄우지 않은 공백
    assert p.manager.start_capture(SID, "rtsp://a") is True          # 뷰어 B 가 루프를 다시 띄운다
    cap._capture_loop(cap._generation)
    p.pump()

    _assert_fresh_session(p, first, "capture_restarted")


# ── 갤러리 저장 뒤, new_track 을 적기 전에 끼어든 리셋 (T-N3) ─────────────


class _GapLock:
    """manager._lock 대역 — armed 뒤 owner 스레드가 처음 잡으려는 순간 on_enter 를 먼저 부른다."""

    def __init__(self, real, on_enter):
        self.real = real
        self.on_enter = on_enter
        self.owner = threading.current_thread()
        self.armed = False

    def __enter__(self):
        if self.armed and threading.current_thread() is self.owner:
            self.armed = False
            self.on_enter()
        return self.real.__enter__()

    def __exit__(self, *exc):
        return self.real.__exit__(*exc)


def test_dupid_reset_after_gallery_save_is_never_followed_by_the_old_new_track(
    monkeypatch, tmp_path
):
    p = _Pipeline(monkeypatch, tmp_path)
    assert p.manager.start_capture(SID, "rtsp://a") is True
    cursor = p.manager.open_tracker_event_cursor(SID)
    reset_done = threading.Event()
    resetter = threading.Thread(target=lambda: (p.manager.stop_capture(SID), reset_done.set()))

    def reset_in_the_gap():
        resetter.start()
        reset_done.wait(timeout=0.5)     # 고친 뒤엔 리셋이 session 락에서 기다린다

    gap = _GapLock(p.manager._lock, reset_in_the_gap)
    gallery = p.manager._gallery
    save = gallery.observe_with_ack

    def save_then_arm(result):
        observation = save(result)
        gap.armed = True                 # 저장 뒤 dispatch 가 manager 락을 잡는 순간 리셋이 끼어든다
        return observation

    monkeypatch.setattr(gallery, "observe_with_ack", save_then_arm)
    monkeypatch.setattr(p.manager, "_lock", gap)
    p.frame()                            # 옛 사람: 새 트랙 1 저장 → 그 틈에 리셋
    resetter.join(timeout=5.0)

    assert reset_done.is_set()
    events = p.manager.drain_tracker_events(SID, cursor)
    reset = {"type": "tracker_reset", "camera_id": SID, "reason": "capture_stopped"}
    assert _new_track_ids(events[events.index(reset):]) == [], (
        "리셋 뒤에 옛 사람의 new_track 이 나갔다"
    )
    assert gallery.thumbnail(1, SID) is None


# ── 느린 뷰어가 이벤트 로그 한도보다 뒤처질 때 (T-N5) ────────────────────


def test_dupid_slow_reader_behind_the_event_log_cap_still_gets_the_reset(monkeypatch, tmp_path):
    p = _Pipeline(monkeypatch, tmp_path)
    p.manager._gallery.max_items = 10_000
    assert p.manager.start_capture(SID, "rtsp://a") is True
    slow = p.manager.open_tracker_event_cursor(SID)
    p.manager._on_decoder_reconnected(SID)
    generation = p.manager._worker._current_generation_locked(SID)
    cap = manager_mod._TRACKER_EVENT_LOG_MAX
    for track_id in range(1, cap + 1):   # 리셋 뒤 새 트랙이 로그 한도만큼 쌓인다
        p.manager._record_results([_person_result(generation, 7, float(track_id), track_id)])

    events = p.manager.drain_tracker_events(SID, slow)
    assert events[0] == {"type": "tracker_reset", "camera_id": SID, "reason": "decoder_reconnected"}
    assert _new_track_ids(events)[-1] == cap
    assert len(p.manager._tracker_events[SID]) == cap
