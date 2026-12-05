import assert from "node:assert/strict";
import { access, readdir, readFile } from "node:fs/promises";
import test from "node:test";

import { sameOriginWsUrl } from "../src/utils/sameOriginWs.ts";


const source = (path: string) => readFile(new URL(path, import.meta.url), "utf8");

// src 아래 .ts · .tsx 전부 — 화면 코드 어디에도 포트 · 자격증명이 남지 않았는지 본다.
async function allSources(): Promise<Array<{ name: string; text: string }>> {
  const root = new URL("../src/", import.meta.url);
  const names = (await readdir(root, { recursive: true })).filter((n) => /\.tsx?$/.test(n));
  return Promise.all(names.map(async (name) => ({ name, text: await readFile(new URL(name, root), "utf8") })));
}


test("추적 WebSocket 주소는 화면과 같은 출처다 — https 화면은 wss, http 개발 서버는 ws", () => {
  // https 화면에서 ws:// 는 브라우저가 막는다(혼합 콘텐츠). backend 포트는 호스트에 열리지 않는다.
  assert.equal(
    sameOriginWsUrl("/api/ipcams/k/ws", { protocol: "https:", host: "cam.example:8443" }),
    "wss://cam.example:8443/api/ipcams/k/ws"
  );
  assert.equal(
    sameOriginWsUrl("/api/ipcams/k/ws", { protocol: "http:", host: "localhost:5173" }),
    "ws://localhost:5173/api/ipcams/k/ws"
  );
});


test("화면 코드에 포트 · 자격증명 빌드 변수와 절대 주소 도우미가 없다", async () => {
  // 부모 rtsp-streaming 의 test_proxy.py::test_screen_never_handles_viewer_credentials 와 같은 금지 목록.
  await assert.rejects(access(new URL("../src/hooks/useApi.ts", import.meta.url)), "useApi.ts 가 남아 있다");
  for (const { name, text } of await allSources()) {
    assert.doesNotMatch(text, /VITE_/, `${name} 에 VITE_ 빌드 변수가 남아 있다`);
    assert.doesNotMatch(text, /btoa\(/, `${name} 에 Basic 인코딩이 남아 있다`);
    assert.doesNotMatch(text, /useApi|apiBase|whepBase/, `${name} 가 지운 useApi 를 쓴다`);
    // SVG 네임스페이스(xmlns="http://www.w3.org/2000/svg" — dev/MockTrackingPreview 의 가짜 썸네일)는 주소가 아니다.
    assert.doesNotMatch(text.replaceAll(/xmlns="[^"]*"/g, ""), /["'`](https?|wss?):\/\//, `${name} 에 절대 주소가 남아 있다`);
  }
});


test("카메라 API · 상태 SSE · WHEP · 추적 WebSocket 을 같은 출처 상대 경로로 부른다", async () => {
  const page = await source("../src/pages/CamerasPage.tsx");
  assert.ok(page.includes("fetch(`/api/ipcams`)"));
  assert.ok(page.includes("new EventSource(`/api/ipcams/events`)"));
  assert.doesNotMatch(page, /\/stats`/, "상태 1초 폴링이 남아 있다");

  const whep = await source("../src/components/WhepPlayer.tsx");
  assert.ok(whep.includes("fetch(`/${streamKey}/whep`"));
  assert.doesNotMatch(whep, /Authorization/);

  const ws = await source("../src/hooks/useTracksWs.ts");
  assert.ok(ws.includes("sameOriginWsUrl(`/api/ipcams/${streamKey}/ws`)"));

  // 추적 갤러리 · 추적기 선택 · 추론 설정도 같은 출처 상대 경로다.
  const tracks = await source("../src/hooks/useTracksApi.ts");
  assert.ok(tracks.includes("fetch(`/api/tracks`)") && tracks.includes("fetch(`/api/tracks/reset`"));
  const tracker = await source("../src/components/TrackerSwitchBar.tsx");
  assert.ok(tracker.includes("fetch(`/api/tracker`"));
  const gallery = await source("../src/components/TrackGalleryPanel.tsx");
  assert.doesNotMatch(gallery, /apiBase/, "썸네일 주소가 절대 주소 도우미를 쓴다");
  // 썸네일은 항목 수만큼 /api/tracks/{id}/thumb 를 부른다 — 지연 로딩이 없으면 nginx /api 한도(순간 250)에 걸려 429 가 난다.
  assert.match(gallery, /<img[^>]*loading="lazy"/s, "썸네일 <img> 에 loading=\"lazy\" 가 없다");
});


test("카메라 수정은 version 을 실어 보내고, 409 는 창을 닫지 않고 backend 안내를 돌려준다", async () => {
  const page = await source("../src/pages/CamerasPage.tsx");
  assert.ok(page.includes("body: JSON.stringify({ name, rtsp_url: rtspUrl, version: editCam.version })"));
  const conflict = page.indexOf("if (resp.status === 409) {");
  const refill = page.indexOf("if (latest && latest.version !== editCam.version) setEditCam(latest);");
  assert.ok(conflict !== -1 && refill > conflict, "버전이 바뀐 때만 수정 창을 최신 값으로 채운다");
  assert.match(page, /async function errorDetail\(resp: Response, fallback: string\): Promise<string>/);
});


test("개발 서버는 /api 를 WebSocket 까지 넘기고, 포트 · 자격증명은 dev.sh 환경변수에서 읽는다", async () => {
  const text = await source("../vite.config.ts");
  // 주석 줄은 뺀다 — 주석의 설명 문구("process.env 대신")를 코드로 읽지 않게.
  const config = text.split("\n").filter((line) => !line.trimStart().startsWith("//")).join("\n");
  assert.ok(config.includes('loadEnv(mode, ".", "")'));
  assert.doesNotMatch(config, /process\.|Buffer|btoa\(/);
  assert.match(config, /"\/api": \{.*\bws: true\b.*\}/);
  assert.ok(config.includes("__ipcam-") && config.includes("/whep") && config.includes("auth:"));
  for (const name of ["BACKEND_PORT", "MEDIAMTX_WEBRTC_PORT", "MEDIAMTX_PATH_PREFIX", "MEDIAMTX_VIEWER_USER", "MEDIAMTX_VIEWER_PASS"]) {
    assert.ok(config.includes(name), `vite.config.ts 가 ${name} 을 읽지 않는다`);
  }
  assert.doesNotMatch(config, /\b\d{4,5}\b/, "포트 숫자가 적혀 있다");
});
