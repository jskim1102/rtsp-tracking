# syntax=docker/dockerfile:1.7
# rtsp-tracking backend — FastAPI + mediamtx control plane + tracker 프로세스 + RTSP 캡처.
# 베이스: python:3.12-slim-trixie (Debian slim), Linux 전용.
# 의존성: pip + requirements.txt (torch+CUDA cu12 휠 포함 → 이미지 ~3GB, GPU/CPU 양용).

FROM python:3.12-slim-trixie

# -----------------------------------------------------------------------------
# 시스템 패키지
#   - libglib2.0-0 : opencv-python-headless 런타임 의존 (GLib)
#   - libgomp1     : torch / ultralytics 런타임 의존 (OpenMP)
#   - ffmpeg       : ffprobe 로 등록 시점 카메라 코덱 감지 (h264=passthrough/else=libx264 결정)
# -----------------------------------------------------------------------------
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgomp1 \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    YOLO_AUTOINSTALL=false \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# -----------------------------------------------------------------------------
# 의존성 설치 (레이어 캐시 극대화)
#   ultralytics tracker 의 lap 런타임은 requirements.txt 핀으로 함께 설치한다.
#   ultralytics 가 X11 의존 opencv-python 을 함께 끌어와 우리가 명시한
#   opencv-python-headless 의 cv2 를 덮어쓴다(headless 이미지에서 libxcb ImportError).
#   → opencv-python 제거 후 headless 강제 재설치로 정리(deepeye Dockerfile 패턴).
# -----------------------------------------------------------------------------
COPY requirements.txt ./
RUN pip install -r requirements.txt \
    && pip uninstall -y opencv-python \
    && pip install --no-deps --force-reinstall opencv-python-headless==4.13.0.92

RUN mkdir -p /app/models

# 애플리케이션 소스 + 마이그레이션 (alembic 이 스키마 정본 — RULES §9)
COPY app ./app
COPY third_party ./third_party
COPY alembic ./alembic
COPY alembic.ini ./
COPY --chmod=0755 docker-entrypoint.sh /app/docker-entrypoint.sh
RUN sed -i 's/\r$//' /app/docker-entrypoint.sh \
    && sed -i '1s/^\xEF\xBB\xBF//' /app/docker-entrypoint.sh \
    && chmod 0755 /app/docker-entrypoint.sh

EXPOSE 8000

# 기동 시 alembic upgrade head 로 스키마 적용 후 uvicorn (init_db create_all 아님).
ENTRYPOINT ["/bin/sh", "/app/docker-entrypoint.sh"]
# SSE 연결이 열려 있으면 uvicorn 이 종료에서 멈춘다 — 8초 뒤 남은 연결을 끊고 내려간다.
# 그 뒤에 종료 처리(추론·추적기 정리 — main.py 의 stream_manager.shutdown)가 돈다.
# Docker 강제 종료(10초)까지 남는 시간은 약 2초다 — 정리가 그보다 길면 강제 종료된다 (볼륨의 DB · 모델에는 영향 없음).
# 추적기 프로세스(SAM3 · YOLO)까지 켠 채 재 보니 종료에 13.8초가 걸려(8초 대기 + 추적기 정상 종료 대기 5초 + 정리) Docker 기본 10초에는 137 로 끝났다.
# 그래서 compose 의 backend 에 stop_grace_period 20초를 준다 (2026-12-04).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-graceful-shutdown", "8"]
