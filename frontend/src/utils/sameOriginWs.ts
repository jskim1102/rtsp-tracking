// 화면과 같은 출처의 WebSocket 주소 — https 화면이면 wss, http(개발 서버)면 ws.
// https 화면에서 ws:// 는 브라우저가 막고(혼합 콘텐츠), backend 포트는 호스트에 열리지 않는다.
// 배포는 frontend 프록시가, 개발은 Vite 개발 서버(dev.sh)가 이 경로를 backend 로 넘긴다.
export function sameOriginWsUrl(
  path: string,
  loc: { protocol: string; host: string } = window.location
): string {
  return `${loc.protocol === "https:" ? "wss:" : "ws:"}//${loc.host}${path}`;
}
