// 라벨·마일스톤·장별 학습 이슈를 만듭니다 (최초 1회). gh CLI 로그인 필요.
//   node tools/github/setup_issues.js            실제 생성
//   node tools/github/setup_issues.js --dry-run  만들 내용만 출력
const { execFileSync } = require("child_process");
const path = require("path");
const DRY = process.argv.includes("--dry-run");
const REPO = process.env.REPO || "NohYounghoon3651/llm-from-scratch-workbook";
const gh = (args, input) => {
  if (DRY) { console.log("gh", args.join(" ").slice(0, 160)); return "1"; }
  return execFileSync("gh", args, { input, encoding: "utf-8" }).trim();
};
const api = (method, ep, fields) =>
  gh(["api", "-X", method, `repos/${REPO}/${ep}`, ...Object.entries(fields).flatMap(([k, v]) => ["-f", `${k}=${v}`])]);

const DECKS = [
  ["ch00", "Chapter00", "ch00", "준비"], ["ch01", "Chapter01", "ch01", "준비"],
  ["ch02", "Chapter02", "ch02", "1단계 구조 구현"], ["ch03", "Chapter03", "ch03", "1단계 구조 구현"],
  ["ch04", "Chapter04", "ch04", "1단계 구조 구현"], ["ch05", "Chapter05", "ch05", "2단계 사전 훈련"],
  ["ch06", "Chapter06", "ch06", "3단계 미세 튜닝"], ["ch07", "Chapter07", "ch07", "3단계 미세 튜닝"],
  ["appA", "AppendixA", "appA", "부록"], ["appD", "AppendixD", "appD", "부록"], ["appE", "AppendixE", "appE", "부록"],
];
const MILESTONES = {
  "준비": "환경 구성과 LLM 개요 (0~1장)",
  "1단계 구조 구현": "데이터 준비, 어텐션, GPT 구조 (2~4장)",
  "2단계 사전 훈련": "사전 훈련과 가중치 로드 (5장)",
  "3단계 미세 튜닝": "분류·지시 미세 튜닝 (6~7장)",
  "부록": "파이토치, 훈련 루프 개선, LoRA (부록 A·D·E)",
};
const LABELS = [
  ["학습", "0E8A16", "장별 학습 이슈"], ["버그", "D73A4A", "실습 오류"], ["질문", "D876E3", "개념 질문"],
  ["슬라이드", "1D76DB", "슬라이드 수정"], ["워크북", "5319E7", "워크시트·정답"], ["CI", "FBCA04", "자동 검증·빌드"],
  ...DECKS.map(([k]) => [k, "C5DEF5", `${k} 관련`]),
];

for (const [name, color, description] of LABELS) {
  try { api("POST", "labels", { name, color, description }); } catch { api("PATCH", `labels/${encodeURIComponent(name)}`, { color, description }); }
}
const ms = {};
for (const [title, description] of Object.entries(MILESTONES)) {
  try { ms[title] = DRY ? "1" : JSON.parse(api("POST", "milestones", { title, description })).number; }
  catch { ms[title] = gh(["api", `repos/${REPO}/milestones`, "--jq", `.[] | select(.title=="${title}") | .number`]); }
}
const B = `https://github.com/${REPO}/blob/main`;
for (const [key, dir, label, stage] of DECKS) {
  const d = require(path.join(__dirname, "..", "slides", "load.js")).loadDeck(key);
  const S = d.slides;
  const goals = S.find((s) => s.type === "cards" && /목표/.test(s.title || ""));
  const labs = S.filter((s) => s.type === "lab");
  const fills = S.filter((s) => s.type === "fill");
  const quiz = S.filter((s) => s.type === "quiz").flatMap((s) => s.qs);
  const body = [
    `> ${S[0].subtitle || ""}`, "",
    `**자료** [슬라이드 PDF](${B}/${dir}/slides/${dir}-slides.pdf) · [가이드](${B}/${dir}/GUIDE.md) · [워크시트](${B}/workbook/${key}-워크시트.md)`, "",
    goals ? "### 학습 목표\n" + goals.cards.map((c) => `- [ ] ${c.h}`).join("\n") + "\n" : "",
    "### 진행", "- [ ] 슬라이드의 코드를 모두 직접 실행했다",
    fills.length ? `- [ ] 빈칸 채우기 ${fills.map((f) => f.id).join(", ")} 완료` : "",
    quiz.length ? `- [ ] 확인 퀴즈 ${quiz.length}문항을 풀었다` : "", "",
    labs.length ? "### 개인 실습\n" + labs.map((l) => `- [ ] 실습 ${l.id}. ${l.title}${l.submit ? ` — 제출: ${l.submit}` : ""}`).join("\n") : "",
    "", "막히는 곳은 이 이슈에 댓글로 남기거나 [실습 오류 이슈](../../issues/new/choose)를 만들어 주세요.",
  ].filter((x) => x !== "").join("\n");
  // GraphQL 없이 REST API 로 생성
  gh(["api", "-X", "POST", `repos/${REPO}/issues`, "--input", "-"],
    JSON.stringify({ title: `📚 ${d.title}`, body, labels: ["학습", label], milestone: Number(ms[stage]) }));
}
console.log("done");
