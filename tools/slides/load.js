// 덱 명세 + 확장 명세(decks/ext/<덱>.js)를 합칩니다. build.js, gen.js, extract.js 가 같은 결과를 씁니다.
// 확장 키: "start"(목표 슬라이드 뒤), "S:<파트번호>"(파트 표지 뒤), "E:<파트번호>"(파트 끝), "A:<슬라이드 제목 앞부분>"(그 슬라이드 뒤), "end"(정리 슬라이드 앞)
const fs = require("fs");
const path = require("path");
function loadDeck(key) {
  const base = require(path.join(__dirname, "decks", key + ".js"));
  const extPath = path.join(__dirname, "decks", "ext", key + ".js");
  if (!fs.existsSync(extPath)) return base;
  const ext = require(extPath);
  const S = base.slides;
  const out = [];
  const secAt = (i) => (S[i].type === "section" ? String(S[i].num) : null);
  const sumIdx = S.findIndex((x) => x.type === "summary");
  const goalIdx = S.findIndex((x) => x.type === "cards" && /목표|완성할 것/.test(x.title || ""));
  let cur = null;
  const used = new Set();
  const take = (k) => { if (ext[k]) { used.add(k); return ext[k]; } return []; };
  const exq = {}; // 파트 앞(S:)에 둔 연습문제는 파트 끝으로 옮김
  S.forEach((sl, i) => {
    const sec = secAt(i);
    if ((sec || i === sumIdx) && cur !== null) { out.push(...take("E:" + cur), ...(exq[cur] || [])); cur = null; }
    if (i === sumIdx) out.push(...take("end"));
    out.push(sl);
    if (sec) { cur = sec; const lst = take("S:" + sec); out.push(...lst.filter((x) => x.type !== "exercise")); exq[sec] = lst.filter((x) => x.type === "exercise"); }
    if (i === goalIdx) out.push(...take("start"));
    for (const k of Object.keys(ext)) if (k.startsWith("A:") && !used.has(k) && (sl.title || "").startsWith(k.slice(2))) out.push(...take(k));
  });
  const missing = Object.keys(ext).filter((k) => !used.has(k));
  if (missing.length) throw new Error(`${key}: 확장 위치를 찾지 못함 ${missing.join(", ")}`);
  return { ...base, slides: out };
}
module.exports = { loadDeck };
