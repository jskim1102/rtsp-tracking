"""config.py 빈 env 안전 기본값 — 빈 문자열(set-but-empty)=미설정으로 폴백 (codex #3).

버그: 빈 문자열을 진짜값으로 취급해 MAX_IPCAMS="" → int("") → ValueError(import 크래시),
CORS_ORIGINS="" → main.py 에서 [""] (뜻 없는 출처 하나). 고침: 빈값=미설정.
CORS 기본값은 리버스 프록시(체크리스트 1번) 뒤로 같은 출처가 되면서 * 에서 빈 목록(다른 출처 허용 안 함)으로 바뀌었다.
config 는 import 시점에 env 를 읽으므로, env 를 세팅하고 importlib.reload 로 재평가해 검증한다.
"""

import importlib
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _restore_config():
    """각 테스트 후 config 를 실제 env 로 재로드 — reload 로 오염된 모듈 전역을 원복(타 테스트 격리)."""
    yield
    import app.config
    importlib.reload(app.config)


def _reload_config(monkeypatch, **env):
    import app.config

    for key, val in env.items():
        monkeypatch.setenv(key, val)
    # load_dotenv(override=False) 라 monkeypatch 로 먼저 세팅한 env 가 .env 보다 우선한다.
    return importlib.reload(app.config)


def test_empty_max_ipcams_falls_back_to_16(monkeypatch):
    config = _reload_config(monkeypatch, MAX_IPCAMS="")
    assert config.MAX_IPCAMS == 16


def test_empty_cors_origins_means_no_cross_origin(monkeypatch):
    """화면과 API 가 같은 출처(프록시)라 기본으로 다른 출처를 열지 않는다 (R-13)."""
    config = _reload_config(monkeypatch, CORS_ORIGINS="")
    assert config.CORS_ORIGINS == ""
    assert config.cors_origin_list(config.CORS_ORIGINS) == []


def test_yolo_weights_dir_defaults_to_backend_models_and_accepts_override(monkeypatch, tmp_path):
    config = _reload_config(monkeypatch, YOLO_WEIGHTS_DIR="")
    assert config.YOLO_WEIGHTS_DIR == Path(__file__).resolve().parents[1] / "models"
    config = _reload_config(monkeypatch, YOLO_WEIGHTS_DIR=str(tmp_path))
    assert config.YOLO_WEIGHTS_DIR == tmp_path


def test_both_empty_imports_without_crash(monkeypatch):
    """둘 다 빈값이어도 import(=reload) 가 ValueError 없이 통과 + 안전기본 적용."""
    config = _reload_config(monkeypatch, MAX_IPCAMS="", CORS_ORIGINS="")
    assert config.MAX_IPCAMS == 16
    assert config.CORS_ORIGINS == ""


def test_set_values_are_respected(monkeypatch):
    """빈값이 아니면 실제 값을 쓴다(폴백이 정상값을 덮지 않는다)."""
    config = _reload_config(monkeypatch, MAX_IPCAMS="32", CORS_ORIGINS="http://example.com:5182")
    assert config.MAX_IPCAMS == 32
    assert config.CORS_ORIGINS == "http://example.com:5182"


@pytest.mark.parametrize(("raw", "expected"), [
    ("", []),  # codex #3: 빈 값이 [""] 가 되지 않는다
    ("*", ["*"]),
    ("http://a:1, ,http://b:2 ", ["http://a:1", "http://b:2"]),
])
def test_cors_origin_list_parses_comma_separated_origins(raw, expected):
    import app.config

    assert app.config.cors_origin_list(raw) == expected


def test_track_gallery_settings_are_bounded_and_storage_is_optional(monkeypatch):
    config = _reload_config(
        monkeypatch,
        TRACK_GALLERY_MAX_ITEMS="999999",
        TRACK_GALLERY_DIR="/var/tmp/rtsp-tracking-gallery",
    )

    assert config.TRACK_GALLERY_MAX_ITEMS == 10_000
    assert config.TRACK_GALLERY_DIR == "/var/tmp/rtsp-tracking-gallery"


def test_empty_tracker_checkpoint_uses_the_transformers_compatible_repository(
    monkeypatch,
):
    config = _reload_config(monkeypatch, TRACKER_CHECKPOINT="")

    assert config.TRACKER_CHECKPOINT == "facebook/sam3"


def test_detector_conf_falls_back_and_clamps(monkeypatch):
    """DETECTOR_CONF 가 숫자가 아니면 기본 0.5, 범위 밖이면 0~1 로 — 전에는 float() 가 YOLO 추적기를 만들 때 터졌다."""
    assert _reload_config(monkeypatch, DETECTOR_CONF="abc").DETECTOR_CONF == 0.5
    assert _reload_config(monkeypatch, DETECTOR_CONF="1.7").DETECTOR_CONF == 1.0
    assert _reload_config(monkeypatch, DETECTOR_CONF="0.3").DETECTOR_CONF == 0.3
