"""main.py 배선 · 추적 WebSocket · 카메라별 추론 설정 — 이 모듈만의 추가분을 동작으로 고정한다.

정본 rtsp-streaming 에는 없는 시험이다 (정본에는 추론 · WebSocket 이 없다).
서버를 띄우지 않는다 — TestClient, 임시 DB, 추론 매니저 · 동기화 루프는 가짜.
test_ipcam_crud.py 는 라우터만 따로 마운트하므로 main.py 에서 줄이 빠져도 잡지 못한다.
"""

import json
import threading
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from starlette.websockets import WebSocketDisconnect

from app import main
from app.database import Base
from app.inference import InferenceResult
from app.models import IpCam
from app.streaming.manager import StreamManager
from app.tracking.base import Track

STREAM_KEY = "rtsp_tracking__ipcam-0a1b2c3d"
SOURCE_ID = f"ipcam-{STREAM_KEY}"
RTSP_URL = "rtsp://user:pass@10.0.0.1/stream"


@pytest.fixture()
def cam_db(tmp_path):
    """카메라 1대가 든 임시 DB — 추적 WS 는 Depends 가 아니라 SessionLocal 을 직접 연다."""
    engine = create_engine(f"sqlite:///{tmp_path / 'ipcam.db'}", connect_args={"check_same_thread": False})
    TestSession = sessionmaker(bind=engine)
    Base.metadata.create_all(bind=engine)
    with TestSession() as db:
        db.add(IpCam(name="cam", rtsp_url=RTSP_URL, stream_key=STREAM_KEY))
        db.commit()
    with patch("app.database.SessionLocal", TestSession):
        yield
    engine.dispose()


@pytest.fixture()
def sm():
    """ipcam.py 가 부르는 추론 매니저를 가짜로 — 실제 RTSP 캡처 · 추적기를 띄우지 않는다."""
    with patch("app.ipcam.stream_manager") as manager:
        manager.start_capture.return_value = True
        manager.drain_tracker_events.return_value = []
        manager.get_source_latest_tracks.return_value = None
        yield manager


# ─── main.py 배선 ───


def test_main_app_mounts_streaming_inference_and_tracks_routes() -> None:
    paths = {route.path for route in main.app.routes}

    assert "/api/ipcams" in paths
    assert "/api/ipcams/events" in paths
    assert "/api/ipcams/{stream_key}/ws" in paths
    assert "/api/ipcams/{stream_key}/inference" in paths
    assert "/internal/mediamtx/hook" in paths
    assert "/api/inference/config" in paths
    assert "/api/tracks" in paths
    assert "/api/tracks/{track_id}/thumb" in paths
    assert "/api/tracks/reset" in paths
    assert "/api/tracker" in paths
    assert "/api/health" in paths
    assert "/api/config" in paths


def test_main_app_has_no_stats_route() -> None:
    """상태는 SSE(/api/ipcams/events)로만 온다 — 폴링용 /stats 는 지워졌다."""
    assert "/api/ipcams/{stream_key}/stats" not in {route.path for route in main.app.routes}


def test_lifespan_runs_tracker_manager_and_sync_loop() -> None:
    """기동 때 추적 매니저와 동기화 루프를 켜고, 종료 때 루프를 깨우고 추적을 정리한다."""
    sync_started = threading.Event()
    seen: dict[str, threading.Event] = {}

    def fake_sync_loop(stop: threading.Event, session_factory) -> None:
        seen["stop"] = stop
        sync_started.set()

    with patch("app.main.init_db") as init_db, \
         patch("app.main.stream_manager") as manager, \
         patch("app.main.run_sync_loop", side_effect=fake_sync_loop):
        with TestClient(main.app):
            assert sync_started.wait(timeout=2)
            init_db.assert_called_once_with()
            manager.startup.assert_called_once_with()
            manager.shutdown.assert_not_called()
            assert not seen["stop"].is_set()

        manager.shutdown.assert_called_once_with()
        assert seen["stop"].is_set()


# ─── 추적 WebSocket ───


def test_tracking_ws_rejects_unknown_stream_key(cam_db, sm) -> None:
    client = TestClient(main.app)

    with pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect("/api/ipcams/rtsp_tracking__ipcam-ffffffff/ws"):
            pass

    assert closed.value.code == 1008
    sm.start_capture.assert_not_called()


def test_tracking_ws_starts_capture_and_stops_it_on_disconnect(cam_db, sm) -> None:
    client = TestClient(main.app)

    with client.websocket_connect(f"/api/ipcams/{STREAM_KEY}/ws"):
        pass

    sm.start_capture.assert_called_once_with(SOURCE_ID, RTSP_URL)
    sm.stop_capture.assert_called_once_with(SOURCE_ID)


def test_tracking_ws_closes_when_capture_cannot_start(cam_db, sm) -> None:
    """RTSP 가 안 열리면 1011 로 닫는다 — start_capture 가 뷰어 수를 이미 되돌렸으므로 stop_capture 는 부르지 않는다."""
    sm.start_capture.return_value = False
    client = TestClient(main.app)

    with client.websocket_connect(f"/api/ipcams/{STREAM_KEY}/ws") as ws:
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_text()

    assert closed.value.code == 1011
    sm.stop_capture.assert_not_called()


def test_tracking_ws_sends_a_new_result_once_as_json(cam_db, sm) -> None:
    """새 추적 결과만 JSON 으로 보낸다 — 같은 timestamp 는 다시 보내지 않는다.

    보내는 쪽(send_text)을 가로챈다 — 시험 클라이언트의 receive_text 는 제한 시간이 없어,
    송출이 빠지면 실패가 아니라 멈춘다.
    """
    sm.get_source_latest_tracks.return_value = InferenceResult(
        source_id=SOURCE_ID,
        timestamp=12.5,
        frame_w=640,
        frame_h=360,
        tracks=[Track(track_id=7, bbox=(10, 20, 110, 220), polygon=None, score=0.9, is_new=True)],
    )
    client = TestClient(main.app)

    with patch("app.ipcam.WebSocket.send_text", new_callable=AsyncMock) as send_text:
        with client.websocket_connect(f"/api/ipcams/{STREAM_KEY}/ws"):
            pass

    sm.get_source_latest_tracks.assert_called_with(SOURCE_ID)
    send_text.assert_awaited_once()
    assert json.loads(send_text.await_args.args[0]) == {
        "type": "tracks",
        "timestamp": 12.5,
        "frame": {"w": 640, "h": 360},
        "items": [
            {
                "track_id": 7,
                "bbox": [10, 20, 110, 220],
                "polygon": None,
                "score": 0.9,
                "is_new": True,
            }
        ],
    }


# ─── 카메라별 추론 설정 API ───


def test_put_inference_applies_enabled_to_the_camera_source() -> None:
    """추적기를 띄우지 않은 진짜 매니저로 확인한다 — 설정은 `ipcam-<stream_key>` 에 걸린다."""
    manager = StreamManager()
    client = TestClient(main.app)

    with patch("app.ipcam.stream_manager", manager):
        before = client.get(f"/api/ipcams/{STREAM_KEY}/inference")
        after = client.put(f"/api/ipcams/{STREAM_KEY}/inference", json={"enabled": False})
        again = client.put(f"/api/ipcams/{STREAM_KEY}/inference", json={})

    assert before.json() == {"enabled": True}
    assert after.status_code == 200
    assert after.json() == {"enabled": False}
    # 빠진 칸은 그대로 둔다.
    assert again.json() == {"enabled": False}
    assert manager.is_source_inference_enabled(SOURCE_ID) is False
