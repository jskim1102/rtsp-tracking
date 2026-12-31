import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const page = await readFile(new URL("../src/pages/CamerasPage.tsx", import.meta.url), "utf8");

test("추적 설정 GET은 저장 중에 시작하지 않고 뒤늦은 응답을 무시한다", () => {
  const load = page.slice(page.indexOf("async function load(streamKey:"), page.indexOf("}, [cams]);"));
  assert.match(load, /if \(requests.get\(streamKey\) === "saving"\) return/);
  assert.match(load, /if \(requests.get\(streamKey\) !== read\) return;\s+setEnabled/);
});

test("같은 카메라의 중복 PUT을 막고 응답 검증 뒤에만 추적 WS를 켠다", () => {
  const toggle = page.slice(page.indexOf("const toggleInference ="), page.indexOf("async function handleSave"));
  assert.match(toggle, /if \(requests.get\(streamKey\) === "saving"\) return/);
  assert.match(toggle, /if \(!r.ok\) throw/);
  assert.match(toggle, /if \(data\?.enabled !== on\) throw new Error\(\);\s+setEnabled/);
  assert.equal(toggle.match(/setEnabled\(/g)?.length, 1);
  assert.match(toggle, /finally \{\s+requests.delete\(streamKey\)/);
});
