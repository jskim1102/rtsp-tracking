import { useState, useEffect, useCallback, useRef } from "react";
import CameraFormModal from "../components/CameraFormModal";
import CameraGrid from "../components/CameraGrid";
import SegmentedToggle from "../components/SegmentedToggle";
import TrackGalleryPanel, {
  type TrackEventEnvelope,
} from "../components/TrackGalleryPanel";
import TrackerSwitchBar from "../components/TrackerSwitchBar";
import type { TrackLifecycleEvent } from "../hooks/useTracksWs";
import {
  GpuUtilTargetUpdater,
  normalizeGpuUtilConfig,
  type GpuUtilConfigStatus,
} from "../utils/gpuUtilControl";

export interface Cam {
  id: number;
  name: string;
  rtsp_url: string;
  stream_key: string;
  created_at: string;
  version: number; // 낙관적 락 — 수정 요청에 실어 보낸다. 다른 사람이 먼저 저장했으면 409.
}

interface Stat {
  active: boolean;
  readers: number;
}

const MAX_IPCAMS_FALLBACK = 16; // spec F4 — /api/config 로딩 전 기본값. 실제 cap 은 백엔드 env.
const DEFAULT_GPU_UTIL_TARGET_PCT = 85;

// 실패 응답에서 backend detail(비어있지 않은 문자열)만 노출, 없거나 비문자열·공백이면 fallback.
// detail 은 <p>{error}</p> 로 렌더되므로 문자열 보장 필수 — 객체/배열 detail 렌더 크래시 차단.
async function errorDetail(resp: Response, fallback: string): Promise<string> {
  // .catch(null) + ?. — 본문이 JSON `null` 이거나 파싱 실패여도 안전(널 역참조 크래시 차단).
  const body = await resp.json().catch(() => null);
  const detail = (body as { detail?: unknown } | null)?.detail;
  return typeof detail === "string" && detail.trim() ? detail : fallback;
}

export default function CamerasPage() {
  const [cams, setCams] = useState<Cam[]>([]);
  const [stats, setStats] = useState<Record<string, Stat>>({});
  // 실측 FPS — 그리드의 WhepPlayer 가 WebRTC getStats 로 올려주는 카메라별 디코딩 프레임레이트.
  const [fps, setFps] = useState<Record<string, number>>({});
  // 실측 track fps — 그리드의 tracking WS가 올려주는 카메라별 메시지 도착률.
  const [trackFps, setTrackFps] = useState<Record<string, number>>({});
  // 등록 cap — 백엔드 /api/config(MAX_IPCAMS env)에서 받음. 프론트 하드코딩 제거(P2-1).
  const [maxIpcams, setMaxIpcams] = useState(MAX_IPCAMS_FALLBACK);
  const [formOpen, setFormOpen] = useState(false);
  const [editCam, setEditCam] = useState<Cam | null>(null);
  const [error, setError] = useState("");
  // 카메라별 remount epoch — RTSP 변경 편집 성공 시 bump(→ CameraGrid key 변경 → 셀 remount).
  // 응답 rtsp_url 은 마스킹(:***@)이라 비번-only 변경을 서버 응답으론 못 잡으므로 이 신호를 쓴다.
  const [playerEpoch, setPlayerEpoch] = useState<Record<number, number>>({});
  const [gpuUtilTargetPct, setGpuUtilTargetPct] = useState(
    DEFAULT_GPU_UTIL_TARGET_PCT
  );
  const [gpuUtilDutyPct, setGpuUtilDutyPct] = useState(0);
  const [gpuDevice, setGpuDevice] = useState("");
  const gpuUtilInitializedRef = useRef(false);
  const gpuUtilUserTouchedRef = useRef(false);
  const gpuUtilUpdaterRef = useRef<GpuUtilTargetUpdater | null>(null);

  // 카메라별 추적 ON/OFF. 전역 tracker 선택 상태는 TrackerSwitchBar가 소유한다.
  const [enabled, setEnabled] = useState<Record<string, boolean>>({});
  const [toggling, setToggling] = useState<Record<string, boolean>>({});
  // 카메라별 최신 조회만 반영한다. 저장을 시작하면 이전 조회는 무효다.
  const inferenceRequests = useRef(new Map<string, symbol | "saving">());
  const [trackEvents, setTrackEvents] = useState<TrackEventEnvelope[]>([]);
  const trackEventSequenceRef = useRef(0);

  // 목록을 다시 받아 화면에 반영하고, 받은 목록을 돌려준다(수정 충돌 때 최신 값을 찾는 데 쓴다).
  const fetchCams = useCallback(async (): Promise<Cam[] | null> => {
    const resp = await fetch(`/api/ipcams`);
    if (!resp.ok) return null;
    const list: Cam[] = await resp.json();
    setCams(list);
    return list;
  }, []);

  useEffect(() => {
    fetchCams();
  }, [fetchCams]);

  // 등록 cap 을 백엔드에서 1회 로딩 (없으면 fallback 유지).
  useEffect(() => {
    fetch(`/api/config`)
      .then((r) => (r.ok ? r.json() : null))
      .then((cfg) => {
        if (cfg?.max_ipcams) setMaxIpcams(cfg.max_ipcams);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    const updater = new GpuUtilTargetUpdater({
      endpoint: `/api/inference/config`,
      initialTarget: DEFAULT_GPU_UTIL_TARGET_PCT / 100,
      onAccepted: (config) => {
        setGpuUtilTargetPct(Math.round(config.gpu_util_target * 100));
        setGpuUtilDutyPct(config.gpu_util_duty * 100);
      },
      onRejected: (lastTarget) => {
        setError("GPU 사용률 설정을 저장하지 못했습니다.");
        setGpuUtilTargetPct(Math.round(lastTarget * 100));
      },
    });
    gpuUtilUpdaterRef.current = updater;
    return () => {
      updater.dispose();
      gpuUtilUpdaterRef.current = null;
    };
  }, []);

  // 모델 lane 전체의 실제 busy duty를 1초마다 표시한다. target은 최초 응답으로만
  // 초기화해 polling이 사용자가 드래그 중인 slider를 덮어쓰지 않게 한다.
  useEffect(() => {
    let cancelled = false;
    async function pollGpuUtil() {
      try {
        const response = await fetch(`/api/inference/config`);
        if (!response.ok) return;
        const rawConfig = (await response.json()) as Partial<GpuUtilConfigStatus> & { device?: string };
        if (cancelled) return;
        setGpuDevice(rawConfig.device?.startsWith("GPU ") ? rawConfig.device : "");
        const config = normalizeGpuUtilConfig(
          rawConfig,
          DEFAULT_GPU_UTIL_TARGET_PCT / 100
        );
        setGpuUtilDutyPct(config.gpu_util_duty * 100);
        if (!gpuUtilInitializedRef.current) {
          gpuUtilInitializedRef.current = true;
          if (!gpuUtilUserTouchedRef.current) {
            gpuUtilUpdaterRef.current?.acceptServerTarget(config.gpu_util_target);
            setGpuUtilTargetPct(Math.round(config.gpu_util_target * 100));
          }
        }
      } catch {
        // 카메라/segmentation 화면은 GPU 상태 endpoint 일시 실패와 독립적으로 유지한다.
      }
    }
    pollGpuUtil();
    const timer = window.setInterval(pollGpuUtil, 1000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    gpuUtilUpdaterRef.current?.schedule(gpuUtilTargetPct / 100);
  }, [gpuUtilTargetPct]);

  // 카메라 상태 SSE — 연결하면 snapshot 으로 전체를 받고, 그 뒤로 바뀐 카메라만 update 로 받는다.
  // 끊겨도 따로 표시하지 않고 마지막 상태를 유지한다 — 네트워크 오류는 브라우저가 알아서 다시 연결한다.
  // 200 이 아닌 응답 등으로 CLOSED 가 되면 브라우저가 다시 연결하지 않아 3초 뒤 새로 연다.
  useEffect(() => {
    let source: EventSource;
    let retry: ReturnType<typeof setTimeout> | undefined;
    function open() {
      source = new EventSource(`/api/ipcams/events`);
      source.addEventListener("snapshot", (e) => setStats(JSON.parse(e.data)));
      source.addEventListener("update", (e) => {
        // 목록에 없는 카메라의 키는 저장만 되고 화면에는 나오지 않는다.
        const { stream_key, ...stat } = JSON.parse(e.data) as Stat & { stream_key: string };
        setStats((prev) => ({ ...prev, [stream_key]: stat }));
      });
      source.onerror = () => {
        if (source.readyState === EventSource.CLOSED) retry = setTimeout(open, 3000);
      };
    }
    open();
    return () => {
      clearTimeout(retry);
      source.close();
    };
  }, []);

  // 승계 backend에서 카메라별 ON/OFF만 로드한다. tracker 선택은 전역 /api/tracker가 소유한다.
  useEffect(() => {
    const requests = inferenceRequests.current;
    const read = Symbol();
    async function load(streamKey: string) {
      if (requests.get(streamKey) === "saving") return;
      requests.set(streamKey, read);
      try {
        const response = await fetch(`/api/ipcams/${streamKey}/inference`);
        if (!response.ok) throw new Error();
        const data = await response.json();
        if (typeof data?.enabled !== "boolean") throw new Error();
        if (requests.get(streamKey) !== read) return;
        setEnabled((prev) => ({ ...prev, [streamKey]: data.enabled }));
      } catch {
        if (requests.get(streamKey) === read) setError("추론 설정을 불러오지 못했습니다.");
      }
    }
    for (const cam of cams) void load(cam.stream_key);
    return () => {
      for (const { stream_key } of cams) {
        if (requests.get(stream_key) === read) requests.delete(stream_key);
      }
    };
  }, [cams]);

  const online = cams.filter((c) => stats[c.stream_key]?.active).length;
  const atCap = cams.length >= maxIpcams;

  const handleFps = useCallback((key: string, f: number) => {
    setFps((prev) => ({ ...prev, [key]: f }));
  }, []);

  const handleTrackFps = useCallback((key: string, f: number) => {
    setTrackFps((prev) => ({ ...prev, [key]: f }));
  }, []);

  const handleTrackEvent = useCallback((event: TrackLifecycleEvent) => {
    trackEventSequenceRef.current += 1;
    const envelope = {
      sequence: trackEventSequenceRef.current,
      event,
    };
    setTrackEvents((previous) => [...previous, envelope].slice(-100));
  }, []);

  const toggleInference = async (streamKey: string, on: boolean) => {
    const requests = inferenceRequests.current;
    if (requests.get(streamKey) === "saving") return;
    requests.set(streamKey, "saving");
    setToggling((prev) => ({ ...prev, [streamKey]: true }));
    setError("");
    try {
      const r = await fetch(`/api/ipcams/${streamKey}/inference`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: on }),
      });
      if (!r.ok) throw new Error();
      const data = await r.json();
      if (data?.enabled !== on) throw new Error();
      setEnabled((prev) => ({ ...prev, [streamKey]: on }));
    } catch {
      setError("추론 설정을 저장하지 못했습니다.");
    } finally {
      requests.delete(streamKey);
      setToggling((prev) => ({ ...prev, [streamKey]: false }));
    }
  };

  // 등록/수정 — 성공 시 null, 실패 시 에러메시지 반환(모달이 표시 + 로딩상태 제어, #124).
  async function handleSave(name: string, rtspUrl: string): Promise<string | null> {
    if (editCam) {
      // 사용자가 입력한 url 이 기존값(마스킹 :***@ 포함)과 다르면 스트림 변경(비번·주소 등).
      // 이름만 바꾼 편집은 여기서 false → remount 하지 않는다(불필요한 WHEP 재연결/깜빡임 방지).
      const urlChanged = rtspUrl !== editCam.rtsp_url;
      const resp = await fetch(`/api/ipcams/${editCam.id}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, rtsp_url: rtspUrl, version: editCam.version }),
      });
      if (resp.status === 409) {
        // 409 는 둘 중 하나다 — 다른 사람이 먼저 저장함(버전 충돌), 같은 카메라에 다른 작업이 진행 중.
        // 창은 그대로 두고, 안내는 backend detail 을 보여 준다.
        const message = await errorDetail(resp, "다른 사람이 먼저 수정했습니다 — 바뀐 값을 확인하고 다시 저장하세요");
        const latest = (await fetchCams())?.find((c) => c.id === editCam.id);
        // 버전이 바뀌었을 때만 입력란을 최신 값으로 채운다 (모달이 editCam 변경을 보고 채움).
        // 버전이 그대로면 아직 아무도 저장하지 않은 것이라 내 입력을 둔다 — 덮으면 다시 저장할 때 내 수정이 사라진다.
        if (latest && latest.version !== editCam.version) setEditCam(latest);
        return message;
      }
      if (!resp.ok) {
        // 백엔드 detail(예: 마스킹 *** 인 채 주소 변경 → 실비번 재입력 안내)을 그대로 노출.
        return await errorDetail(resp, "카메라 수정에 실패했습니다.");
      }
      // RTSP 변경 성공 시에만 셀 remount 신호 bump(비번-only 편집도 새 자격증명으로 WHEP 재연결).
      if (urlChanged) {
        const id = editCam.id;
        setPlayerEpoch((prev) => ({ ...prev, [id]: (prev[id] ?? 0) + 1 }));
      }
    } else {
      const resp = await fetch(`/api/ipcams`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, rtsp_url: rtspUrl }),
      });
      if (resp.status === 409) {
        return await errorDetail(resp, `최대 ${maxIpcams}대까지 등록할 수 있습니다`);
      }
      // 409 외 실패(예: 503 mediamtx 미가용, 400 URL 검증)도 backend detail 노출 — PUT 경로와 일관.
      if (!resp.ok) return await errorDetail(resp, "카메라 등록에 실패했습니다.");
    }
    await fetchCams();
    return null;
  }

  async function deleteCam(cam: Cam) {
    if (!window.confirm(`${cam.name} 삭제?`)) return;
    const resp = await fetch(`/api/ipcams/${cam.id}`, { method: "DELETE" });
    if (!resp.ok) {
      // 백엔드 detail(예: 다른 작업 진행 중 409)을 그대로 노출 — PUT 경로와 일관.
      setError(await errorDetail(resp, "카메라 삭제에 실패했습니다."));
      return;
    }
    await fetchCams();
  }

  // 카메라별 추론 실활성 여부 (추론 ON && 모델 ≥ 1) — 그리드 오버레이/ WS 가 이걸로 켜고 끔.
  const inferenceActive: Record<string, boolean> = Object.fromEntries(
    cams.map((cam) => [cam.stream_key, enabled[cam.stream_key] ?? false])
  );

  return (
    <main className="app">
      <TrackerSwitchBar />

      <header className="page-head">
        <div>
          <h1>RTSP Tracking</h1>
          <p className="subtitle">카메라 관리 · 사람 추적</p>
        </div>
        <div style={{ display: "flex", gap: 8 }}>
          <button
            className="primary"
            disabled={atCap}
            onClick={() => {
              setEditCam(null);
              setFormOpen(true);
            }}
          >
            + 카메라 등록
          </button>
        </div>
      </header>

      {error && <p className="form-error">{error}</p>}

      <section className="summary">
        <div className="summary-cell">
          <div className="summary-label">전체 카메라</div>
          <div className="summary-value">{cams.length}</div>
        </div>
        <div className="summary-cell">
          <div className="summary-label">온라인</div>
          <div className="summary-value">
            {online}
            <span className="summary-sub"> / {cams.length}</span>
          </div>
        </div>
      </section>

      <table>
        <thead>
          <tr>
            <th style={{ width: 180 }}>카메라</th>
            <th>RTSP URL</th>
            <th style={{ width: 110 }}>상태</th>
            <th style={{ width: 95 }}>FPS(track)</th>
            <th style={{ width: 120 }}>추적</th>
            <th style={{ width: 140, textAlign: "right" }}>관리</th>
          </tr>
        </thead>
        <tbody>
          {cams.map((cam) => {
            const st = stats[cam.stream_key];
            const active = st?.active ?? false;
            const camEnabled = enabled[cam.stream_key] ?? false;
            return (
              <tr key={cam.id}>
                <td>
                  <div className="cam-id">CAM-{String(cam.id).padStart(2, "0")}</div>
                  <div className="cam-name">{cam.name}</div>
                </td>
                <td className="url-cell">{cam.rtsp_url}</td>
                <td>
                  <span className={active ? "status status-on" : "status status-off"}>
                    {active ? "● 온라인" : "● 오프라인"}
                  </span>
                </td>
                <td>{active && fps[cam.stream_key] != null
                  ? `${fps[cam.stream_key].toFixed(1)}${
                      inferenceActive[cam.stream_key] && trackFps[cam.stream_key] != null && trackFps[cam.stream_key] > 0
                        ? ` (${trackFps[cam.stream_key].toFixed(1)})`
                        : ""}`
                  : "—"}</td>
                <td>
                  <SegmentedToggle
                    enabled={camEnabled}
                    disabled={toggling[cam.stream_key]}
                    onChange={(on) => toggleInference(cam.stream_key, on)}
                  />
                </td>
                <td style={{ textAlign: "right", whiteSpace: "nowrap" }}>
                  <button
                    onClick={() => {
                      setEditCam(cam);
                      setFormOpen(true);
                    }}
                  >
                    수정
                  </button>{" "}
                  <button className="danger" onClick={() => deleteCam(cam)}>
                    삭제
                  </button>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>

      <section className="gpu-util-control" aria-labelledby="gpu-util-label">
        <div className="gpu-util-copy">
          <label id="gpu-util-label" htmlFor="gpu-util-target">
            최대 GPU 사용 %
          </label>
          <p>카메라 수와 tracker 부하에 맞춰 track FPS를 자동 배분합니다.</p>
        </div>
        <div className="gpu-util-slider">
          <input
            id="gpu-util-target"
            type="range"
            min="10"
            max="100"
            step="1"
            value={gpuUtilTargetPct}
            onChange={(event) => {
              gpuUtilUserTouchedRef.current = true;
              setError("");
              setGpuUtilTargetPct(Number(event.target.value));
            }}
          />
          <output htmlFor="gpu-util-target">{gpuUtilTargetPct}%</output>
        </div>
        <div className="gpu-util-duty" aria-live="polite">
          <span>{gpuDevice || "현재 측정"}</span>
          <strong>{gpuUtilDutyPct.toFixed(0)}%</strong>
        </div>
      </section>

      <section className="live-section">
        <h2 className="grid-heading">실시간 그리드</h2>
        <CameraGrid
          cams={cams}
          onFps={handleFps}
          onTrackFps={handleTrackFps}
          onTrackEvent={handleTrackEvent}
          inferenceActive={inferenceActive}
          epochs={playerEpoch}
        />
      </section>

      <TrackGalleryPanel cams={cams} trackEvents={trackEvents} />

      <CameraFormModal
        open={formOpen}
        editCam={editCam}
        onClose={() => setFormOpen(false)}
        onSave={handleSave}
      />
    </main>
  );
}
