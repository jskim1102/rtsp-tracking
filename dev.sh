#!/usr/bin/env bash
# dev.sh — 호스트 dev 러너 표준 템플릿 (RULES §13·§5.5 규격, 2026-08-04 통일)
#
# 사용: ./dev.sh up | ./dev.sh down
# 계약 (전 프로젝트 공통 — 이 파일의 "가변부" 밖은 수정하지 않는다):
#   up   = 사전 port-free 체크 → 서비스들 백그라운드(setsid) 기동 → pid 기록
#          → 기동 직후 생존 확인. stale pidfile 은 자가치유.
#   down = pid 로 프로세스그룹 종료 → **포트가 실제로 비워질 때까지 대기**
#          (reloader/워커 잔존 레이스 방지 — §5.5).
#   로그 = .dev-logs/<service>.log, pid = .dev.pids
#
# ── 가변부: 이 프로젝트의 서비스 정의 (CTO/Codex 는 여기만 채운다) ──────────
# SERVICES: "이름|작업디렉토리|기동커맨드" 한 줄씩. 커맨드는 exec 로 끝나는
# bash -c 문자열 — env 치환(DB/MTX 호스트 등 §5.5 미러링)은 커맨드 안에서.
project_services() {
  # mediamtx(self-host, image-only)는 compose 수명주기로 별도 관리 — dev.sh 는 native 앱만.
  # backend: docker-entrypoint 동치 (alembic upgrade head 후 uvicorn, RULES §9) +
  #   native 는 mediamtx 를 호스트 게시포트로 호출(.env 의 docker DNS 값 override).
  #   SSE 연결이 열려 있으면 --reload·종료가 멈춘다 — 8초 뒤 남은 연결을 끊는다.
  # frontend: Vite 개발 서버가 /api 는 백엔드로, WHEP 는 MediaMTX 로 넘긴다 (배포의 frontend 프록시와 같은 경로).
  #   추적 결과 WebSocket(/api/ipcams/<stream_key>/ws)도 /api 프록시로 넘어간다 — vite.config.ts 의 ws: true 가 있어야 한다.
  #   VITE_ 이름은 화면 코드에 드러나므로 쓰지 않는다 — vite.config.ts 가 loadEnv 로 읽는다. 접두사 기본값은 backend 와 같다.
  SERVICES=(
    "backend|backend|source .venv/bin/activate && export YOLO_AUTOINSTALL=false && export MEDIAMTX_API='http://127.0.0.1:${MEDIAMTX_API_PORT}' && export MEDIAMTX_PATH_PREFIX=\${MEDIAMTX_PATH_PREFIX:-rtsp_tracking} && alembic upgrade head && exec uvicorn app.main:app --host ${DEV_BIND_ADDRESS} --port ${BACKEND_PORT} --reload --timeout-graceful-shutdown 8"
    "frontend|frontend|BACKEND_PORT='${BACKEND_PORT}' MEDIAMTX_WEBRTC_PORT='${MEDIAMTX_WEBRTC_PORT}' MEDIAMTX_PATH_PREFIX='${MEDIAMTX_PATH_PREFIX:-rtsp_tracking}' MEDIAMTX_VIEWER_USER='${MEDIAMTX_VIEWER_USER:-viewer_rtsp_tracking}' exec npm run dev -- --host ${DEV_BIND_ADDRESS} --port ${FRONTEND_PORT} --strictPort"
  )
  PORTS=("${BACKEND_PORT}" "${FRONTEND_PORT}")
}

pre_up()    { docker compose up -d mediamtx; }
post_down() { docker compose stop mediamtx; }
project_extra() { echo "usage: ./dev.sh up|down"; exit 2; }
# ── 가변부 끝 ───────────────────────────────────────────────────────────────

load_env_file() {
  local env_file="$1" line key value first last
  [ -f "$env_file" ] || return 0
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%$'\r'}"
    case "$line" in ''|\#*) continue ;; esac
    case "$line" in *=*) ;; *) continue ;; esac
    key="${line%%=*}"
    value="${line#*=}"
    [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    if [ "${#value}" -ge 2 ]; then
      first="${value:0:1}"
      last="${value: -1}"
      if { [ "$first" = '"' ] && [ "$last" = '"' ]; } || \
         { [ "$first" = "'" ] && [ "$last" = "'" ]; }; then
        value="${value:1:${#value}-2}"
      fi
    fi
    export "$key=$value"
  done < "$env_file"
}

if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  return 0
fi

set -euo pipefail
cd "$(dirname "$0")"
# .env 로드 — `source` 대신 리터럴 KEY=VALUE 파싱: 따옴표 없는 공백값
# (예: GOOGLE_SCOPE=openid email profile)이 bash 명령으로 실행돼 즉사하는
# 사고 방지 + docker env_file 파싱과 의미 동치 (§5.5 env 미러링).
if [ -f .env ]; then
  set -a
  load_env_file .env
  set +a
fi
PIDFILE=.dev.pids
LOGDIR=.dev-logs

port_in_use() { python3 -c "
import socket,sys
s=socket.socket(); s.settimeout(0.1)
sys.exit(0 if s.connect_ex(('127.0.0.1',int(sys.argv[1])))==0 else 1)" "$1"; }

wait_port_free() {
  for _ in $(seq 1 50); do port_in_use "$1" || return 0; sleep 0.1; done
  echo "warn: port $1 이 비워지지 않음" >&2; return 1
}

wait_port_listen() {
  local port="$1" pid="$2" name="$3"
  for _ in $(seq 1 100); do
    port_in_use "$port" && return 0
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "error: $name 기동 실패 — $LOGDIR/$name.log 확인" >&2
      return 1
    fi
    sleep 0.1
  done
  echo "error: $name 포트 $port LISTEN 대기 시간 초과 — $LOGDIR/$name.log 확인" >&2
  return 1
}

# Shared host
DEV_BIND_ADDRESS=0.0.0.0
dev_hostname=$(hostname -s) || exit 1
if [[ "$dev_hostname" == deepi-a6000 && "${1:-}" =~ ^(up|down)$ ]]; then
  DEV_BIND_ADDRESS=127.0.0.1
  CUDA_VISIBLE_DEVICES=$(python3 -IB - "$1" <<'PY'
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / "harness"))
from engine import host, ports
try:
    if not host.is_shared() or Path(".dev.pids").is_symlink():
        raise RuntimeError("호스트와 PID 파일을 확인하세요")
    published, dev, _ = ports.checked_project_ports(Path.cwd(), os.environ)
    if sys.argv[1] == "down":
        if not dev:
            raise RuntimeError("이 빌드가 실행한 dev 프로세스를 확인하지 못했습니다")
    else:
        if dev or published.intersection({os.getenv("BACKEND_PORT"), os.getenv("FRONTEND_PORT")}):
            raise RuntimeError("이미 실행 중입니다")
        print(host.gpu_env()["CUDA_VISIBLE_DEVICES"])
except RuntimeError as exc:
    sys.exit(str(exc))
PY
  ) || exit 1
  export CUDA_VISIBLE_DEVICES
fi
# End shared host

case "${1:-}" in
  up)
    project_services
    # stale pidfile 자가치유: 살아있는 pid 있으면 거부, 전부 죽었으면 정리 후 진행.
    if [ -f "$PIDFILE" ]; then
      alive=""
      while read -r p; do kill -0 "$p" 2>/dev/null && alive=1 || true; done <"$PIDFILE"
      if [ -n "$alive" ]; then echo "already up — ./dev.sh down 먼저"; exit 1; fi
      echo "stale $PIDFILE 정리 후 재기동"; rm -f "$PIDFILE"
    fi
    for port in "${PORTS[@]}"; do
      if port_in_use "$port"; then echo "error: port $port 사용중 — 선점 프로세스 확인" >&2; exit 1; fi
    done
    mkdir -p "$LOGDIR"
    pre_up
    service_index=0
    for svc in "${SERVICES[@]}"; do
      name="${svc%%|*}"; rest="${svc#*|}"; dir="${rest%%|*}"; cmd="${rest#*|}"
      setsid bash -c "cd '$dir' && $cmd" >"$LOGDIR/$name.log" 2>&1 &
      pid=$!
      echo "$pid" >>"$PIDFILE"
      port="${PORTS[$service_index]}"
      wait_port_listen "$port" "$pid" "$name" || exit 1
      service_index=$((service_index + 1))
    done
    echo "up — ports: ${PORTS[*]} (logs: $LOGDIR/)"
    ;;
  down)
    project_services
    [ -f "$PIDFILE" ] || { echo "not running"; exit 0; }
    while read -r pid; do kill -- "-$pid" 2>/dev/null || kill "$pid" 2>/dev/null || true; done <"$PIDFILE"
    rm -f "$PIDFILE"
    for port in "${PORTS[@]}"; do wait_port_free "$port" || true; done
    post_down
    echo "down — ports free: ${PORTS[*]}"
    ;;
  *) project_extra "$@" ;;
esac
