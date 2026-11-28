// 슬라이드에 넣을 GitHub 링크 정보 (저장소 구조에서 자동으로 만듭니다)
const fs = require("fs");
const path = require("path");

const OWNER_REPO = "NohYounghoon3651/llm-from-scratch-workbook";
const REPO = `https://github.com/${OWNER_REPO}`;
const BLOB = `${REPO}/blob/main`;
const TREE = `${REPO}/tree/main`;
const ROOT = path.join(__dirname, "..", "..");
const ORDER = ["ch00", "ch01", "ch02", "ch03", "ch04", "ch05", "ch06", "ch07", "appA", "appD", "appE"];
const DIR = { ch00: "Chapter00", ch01: "Chapter01", ch02: "Chapter02", ch03: "Chapter03", ch04: "Chapter04", ch05: "Chapter05",
  ch06: "Chapter06", ch07: "Chapter07", appA: "AppendixA", appD: "AppendixD", appE: "AppendixE" };
// 학습 이슈 번호 (tools/github/setup_issues.js 가 이 순서로 만듦: #1 = 0장 … #11 = 부록 E)
const ISSUE = Object.fromEntries(ORDER.map((k, i) => [k, i + 1]));

let LINEMAP = {};
try { LINEMAP = JSON.parse(fs.readFileSync(path.join(__dirname, "linemap.json"), "utf-8")); } catch { /* gen.js 실행 전 */ }

// GitHub 마크다운 제목 앵커 규칙
function anchor(heading) {
  return heading.trim().toLowerCase().replace(/[^\p{L}\p{N}\s_-]/gu, "").replace(/\s/g, "-");
}
const enc = (u) => encodeURI(u);
const blob = (p, frag) => enc(`${BLOB}/${p}`) + (frag ? "#" + encodeURIComponent(frag).replace(/%2D/g, "-") : "");
const tree = (p) => enc(`${TREE}/${p}`);

function wikiPage(key, title) {
  const short = key.startsWith("app") ? `부록${key.slice(3)}` : `${key.slice(2)}장`;
  const parts = title.replace(/[·,()]/g, "").replace(/\s+/g, "-").split("-").slice(key.startsWith("app") ? 2 : 1).join("-");
  return `${short}-${parts}`;
}

function info(key, spec) {
  const dir = DIR[key];
  const main = path.join(ROOT, dir, "01_main-chapter-code");
  const ls = (p) => { try { return fs.readdirSync(p).filter((f) => !f.startsWith(".") && f !== "__pycache__").sort(); } catch { return []; } };
  const mainFiles = ls(main);
  const bonus = ls(path.join(ROOT, dir)).filter((f) => /^0[2-9]_|^1\d_/.test(f));
  const idx = ORDER.indexOf(key);
  const next = ORDER[idx + 1];
  const i = {
    key, dir, issue: ISSUE[key],
    issueUrl: `${REPO}/issues/${ISSUE[key]}`,
    guide: `${dir}/GUIDE.md`, guideUrl: blob(`${dir}/GUIDE.md`),
    script: `${dir}/workbook/${key}_slides.py`,
    hasScript: fs.existsSync(path.join(ROOT, dir, "workbook", `${key}_slides.py`)),
    worksheet: `workbook/${key}-워크시트.md`, worksheetUrl: blob(`workbook/${key}-워크시트.md`),
    wiki: `${REPO}/wiki/${enc(wikiPage(key, spec.title))}`,
    trouble: `${REPO}/wiki/${enc("자주-발생하는-문제")}`,
    discussions: `${REPO}/discussions`,
    newIssue: `${REPO}/issues/new/choose`,
    folderUrl: tree(dir),
    mainDir: `${dir}/01_main-chapter-code`, mainUrl: tree(`${dir}/01_main-chapter-code`),
    mainFiles, bonus,
    notebooks: mainFiles.filter((f) => f.endsWith(".ipynb") && !/exercise|load-finetuned/.test(f)),
    solutions: mainFiles.filter((f) => /exercise-solutions/.test(f)),
    modules: mainFiles.filter((f) => f.endsWith(".py")),
    data: mainFiles.filter((f) => /\.(txt|json)$/.test(f)),
    next: next ? { key: next, dir: DIR[next], guideUrl: blob(`${DIR[next]}/GUIDE.md`), issueUrl: `${REPO}/issues/${ISSUE[next]}` } : null,
  };
  i.lines = (slideIdx) => LINEMAP[`${key}:${slideIdx}`];
  i.scriptUrl = (slideIdx) => {
    const r = LINEMAP[`${key}:${slideIdx}`];
    return blob(i.script) + (r ? `#L${r[0]}-L${r[1]}` : "");
  };
  i.fileUrl = (p) => blob(p);
  i.treeUrl = (p) => tree(p);
  i.ws = (heading) => blob(i.worksheet, anchor(heading));
  i.guideAnchor = (heading) => blob(i.guide, anchor(heading));
  return i;
}

module.exports = { REPO, BLOB, OWNER_REPO, info, anchor, blob, tree, ORDER, DIR };
