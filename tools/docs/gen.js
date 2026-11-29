// 슬라이드 덱 명세(tools/slides/decks/*.js)에서 문서를 생성합니다.
//   ChapterXX/GUIDE.md                 장별 학습 가이드 (학생용)
//   ChapterXX/workbook/chXX_slides.py  슬라이드 코드를 순서대로 모은 실행 스크립트
//   workbook/chXX-워크시트.md            실습·빈칸·퀴즈·과제 (정답 없음)
//   instructor/answers/chXX-정답.md     실습·빈칸·퀴즈 정답과 해설 (강사용)
//   docs/wiki/NN-장-제목.md              위키 장 페이지
// 사용법: node tools/docs/gen.js
const fs = require("fs");
const path = require("path");
const BLOB = "https://github.com/NohYounghoon3651/llm-from-scratch-workbook/blob/main";
const ROOT = path.join(__dirname, "..", "..");
const DECKS = [
  ["ch00", "Chapter00"], ["ch01", "Chapter01"], ["ch02", "Chapter02"], ["ch03", "Chapter03"],
  ["ch04", "Chapter04"], ["ch05", "Chapter05"], ["ch06", "Chapter06"], ["ch07", "Chapter07"],
  ["appA", "AppendixA"], ["appD", "AppendixD"], ["appE", "AppendixE"],
];
const FILL_ANS = {
  ch02: ["len(token_ids) - max_length", "i + max_length", "i + 1", "math.ceil((len(ids) - 3) / 2)"],
  ch03: ["self.num_heads", "self.head_dim", "2", "3", "-torch.inf", "k.shape[-1]**0.5", "contiguous", "self.d_out"],
  ch04: ["x", "norm1", "x", "shortcut", "ff"],
  ch05: ["True", "cumsum", ":-1", "float('-inf')", "sorted_idx"],
  ch06: ["-1", "0", "0", "tp + fp", "tp + fn"],
  ch07: ["1", ":-1", "1:", "1", "1:"],
};
const W = (p, s) => { fs.mkdirSync(path.dirname(p), { recursive: true }); fs.writeFileSync(p, s.replace(/\n{3,}/g, "\n\n")); };
const arr = (x) => (x == null ? [] : Array.isArray(x) ? x : [x]);
const li = (xs, pre = "- ") => arr(xs).map((x) => pre + x).join("\n");
const fence = (code, lang = "python") => "```" + (lang === "bash" ? "bash" : lang) + "\n" + code + "\n```";
const slug = (d) => d.title.replace(/[·,()]/g, "").replace(/\s+/g, "-");

const index = [];
const LINEMAP = {};
for (const [key, dir] of DECKS) {
  const d = require(path.join(ROOT, "tools", "slides", "load.js")).loadDeck(key);
  const S = d.slides;
  const cover = S[0];
  const goals = S.find((s) => s.type === "cards" && /목표/.test(s.title || ""));
  const trouble = S.filter((s) => s.type === "trouble").flatMap((s) => s.rows);
  const labs = S.filter((s) => s.type === "lab");
  const fills = S.filter((s) => s.type === "fill");
  const quiz = S.filter((s) => s.type === "quiz").flatMap((s) => s.qs);
  const hw = S.filter((s) => s.type === "homework").flatMap((s) => s.items);
  const sum = S.find((s) => s.type === "summary");
  const exs = S.filter((s) => s.type === "exercise");
  const sections = S.filter((s) => s.type === "section");
  const n = key.replace("ch", "").replace("app", "");
  const short = key.startsWith("app") ? `부록${n}` : `${n}장`;
  index.push({ key, dir, d, short, labs, fills, quiz });

  // ---------- 실행 스크립트 ----------
  let py = [];
  const runnable = S.filter((s) => s.code && s.type !== "exercise" && (s.lang || "py") !== "bash");
  if (runnable.length) {
    py.push(`# ${d.title} — 슬라이드 코드 실행 스크립트 (tools/docs/gen.js 로 생성, 직접 수정 금지)`);
    py.push(`# 슬라이드와 같은 순서로 실행합니다. 장 폴더의 실습 준비 슬라이드대로 파일을 복사한 작업 폴더에서 실행하세요.`);
    py.push(`# 빈칸 채우기 슬라이드는 주석으로만 넣었습니다 (workbook/${key}-워크시트.md 참고).\n`);
    for (const s of runnable) {
      py.push(`\n# %% ${s.type === "fill" ? "[빈칸 실습] " : ""}${s.title || s.id}`);
      let code = s.code;
      if (s.type === "fill") { py.push(code.split("\n").map((l) => "# " + l).join("\n")); continue; }
      if (code.includes("google.colab")) { py.push("# (Colab 전용 셀)\n" + code.split("\n").map((l) => "# " + l).join("\n")); continue; }
      code = code.split("\n").map((l) => (l.trim().startsWith("!") ? "# " + l + "   # 노트북 셸 명령: 터미널에서 실행" : l)).join("\n");
      code = code.replace(/^(\S.*)#\s*KeyError 발생\s*$/m, "try:\n    $1# KeyError 발생 (의도된 오류)\nexcept KeyError as e:\n    print('의도된 KeyError:', e)");
      py.push(code);
    }
    const text = (py.join("\n") + "\n").replace(/\n{3,}/g, "\n\n");
    W(path.join(ROOT, dir, "workbook", `${key}_slides.py`), text);
    // 슬라이드 → 스크립트 줄 번호 (슬라이드의 GitHub 링크용)
    const L = text.split("\n");
    const marks = L.map((l, i) => (l.startsWith("# %% ") ? i + 1 : 0)).filter(Boolean);
    runnable.forEach((s, k) => {
      const a = marks[k], b0 = (marks[k + 1] || L.length) - 1;
      let b = b0; while (b > a && !L[b - 1].trim()) b--;
      LINEMAP[`${key}:${S.indexOf(s)}`] = [a, b];
    });
  }

  // ---------- 워크시트 (학생용) ----------
  let ws = [`# ${d.title} — 워크시트`, "", `> ${cover.subtitle || ""}`, "", `이름: ________  학번: ________  제출일: ________`, ""];
  if (labs.length) {
    ws.push("## 개인 실습", "");
    for (const l of labs) {
      ws.push(`### 실습 ${l.id}. ${l.title}`, "", `**목표** ${l.goal}`, "", "**단계**", "", li(l.steps, "1. "), "");
      if (l.check) ws.push("**확인 기준**", "", li(l.check, "- [ ] "), "");
      if (l.submit) ws.push(`**제출물** ${l.submit}`, "");
      ws.push("**결과·해석**", "", "> ", "");
    }
  }
  if (fills.length) {
    ws.push("## 빈칸 채우기", "");
    for (const f of fills) {
      ws.push(`### 빈칸 ${f.id}. ${f.title}`, "", f.desc || "", "", fence(f.code), "");
      if (f.hints) ws.push("힌트", "", li(f.hints), "");
    }
  }
  if (exs.length) {
    ws.push("## 연습문제", "");
    for (const e of exs) {
      ws.push(`### 연습 ${e.id}. ${e.title}`, "", li([].concat(e.q)), "");
      if (e.code) ws.push(fence(e.code), "");
      if (e.hint) ws.push("힌트: " + [].concat(e.hint).join(" / "), "");
      ws.push("풀이:", "", "> ", "");
    }
  }
  if (quiz.length) {
    ws.push("## 확인 퀴즈", "");
    quiz.forEach((q, i) => ws.push(`${i + 1}. ${q.q}`, "", "   답: ", ""));
  }
  if (hw.length) {
    ws.push("## 과제", "");
    for (const h of hw) ws.push(`### ${h.h}`, "", li(h.t), "");
  }
  W(path.join(ROOT, "workbook", `${key}-워크시트.md`), ws.join("\n"));

  // ---------- 정답 (강사용) ----------
  let an = [`# ${d.title} — 정답과 해설 (강사용)`, "", "> 학생 배포 전 확인하세요. 수치 정답은 tools/verify 로 검증했습니다.", ""];
  if (labs.length) {
    an.push("## 개인 실습", "");
    for (const l of labs) an.push(`### 실습 ${l.id}. ${l.title}`, "", l.answer ? fence(l.answer, "text") : "(자유 과제)", "");
  }
  if (fills.length) {
    an.push("## 빈칸 채우기", "");
    for (const f of fills) {
      const ans = FILL_ANS[key] || [];
      an.push(`### 빈칸 ${f.id}. ${f.title}`, "", ans.length ? li(ans.map((a, i) => `빈칸 ${i + 1}: \`${a}\``)) : "", "");
      if (f.answer) an.push(fence(f.answer, "text"), "");
    }
  }
  if (exs.length) {
    an.push("## 연습문제", "");
    for (const e of exs) an.push(`### 연습 ${e.id}. ${e.title}`, "", e.answer, "");
  }
  if (quiz.length) {
    an.push("## 확인 퀴즈", "");
    quiz.forEach((q, i) => an.push(`${i + 1}. ${q.q}`, `   - **정답:** ${q.a}`, ""));
  }
  W(path.join(ROOT, "instructor", "answers", `${key}-정답.md`), an.join("\n"));

  // ---------- 장 가이드 ----------
  let g = [`# ${d.title} — 학습 가이드`, "", `> ${cover.subtitle || ""}`, "", `${(cover.meta || "").replace(/\s*\|\s*/g, " · ")}`, ""];
  g.push("## 자료", "", "| 자료 | 위치 |", "|---|---|",
    runnable.length ? `| 슬라이드 코드 스크립트 | [workbook/${key}_slides.py](workbook/${key}_slides.py) |` : "",
    `| 워크시트 | [../workbook/${key}-워크시트.md](../workbook/${key}-워크시트.md) |`,
    fs.existsSync(path.join(ROOT, dir, "01_main-chapter-code")) ? `| 원본 예제 코드 (길벗) | [01_main-chapter-code](01_main-chapter-code) |` : "", "");
  if (goals) {
    g.push("## 학습 목표", "");
    goals.cards.forEach((c, i) => g.push(`${i + 1}. **${c.h}** — ${arr(c.t).join(" ")}`));
    g.push("");
  }
  if (sections.length) {
    g.push("## 진행 순서", "");
    sections.forEach((s) => g.push(`${s.num}. **${s.title}** — ${s.desc || ""}`));
    g.push("");
  }
  if (runnable.length) {
    g.push("## 실행 방법", "",
      "슬라이드의 **실습 준비** 장표대로 작업 폴더를 만든 뒤, 노트북에 셀을 하나씩 옮겨 실행하는 것이 기본입니다. 한 번에 확인하려면:", "",
      fence(`source ~/llm/.venv/bin/activate\ncd ~/llm/my-labs/${key}          # 실습 준비 슬라이드에서 만든 폴더\npython ~/llm/llm-from-scratch-workbook/${dir}/workbook/${key}_slides.py`, "bash"), "");
  }
  if (labs.length) {
    g.push("## 개인 실습", "", "| 번호 | 실습 | 제출물 |", "|---|---|---|");
    labs.forEach((l) => g.push(`| ${l.id} | ${l.title} | ${(l.submit || "").replace(/\|/g, "/")} |`));
    g.push("");
  }
  if (trouble.length) {
    g.push("## 자주 발생하는 문제", "", "| 증상 | 원인 | 해결 |", "|---|---|---|");
    trouble.forEach((r) => g.push(`| ${r.map((c) => String(c).replace(/\|/g, "/")).join(" | ")} |`));
    g.push("");
  }
  if (sum) g.push("## 정리", "", li(sum.items), "", sum.next ? `**다음:** ${sum.next}` : "", "");
  W(path.join(ROOT, dir, "GUIDE.md"), g.filter((x) => x !== null).join("\n"));
  W(path.join(ROOT, "docs", "wiki", `${short.padStart(key.startsWith("app") ? 0 : 3, "0")}-${slug(d).split("-").slice(key.startsWith("app") ? 2 : 1).join("-")}.md`),
    g.join("\n").replace(/\]\((slides|workbook|01_main)/g, `](${BLOB}/${dir}/$1`).replace(/\]\(\.\.\/workbook/g, `](${BLOB}/workbook`));
}

// ---------- 목차 ----------
const toc = index.map((x) => `| ${x.short} | [${x.d.title}](../${x.dir}/GUIDE.md) | ${x.labs.length} | ${x.fills.length} | ${x.quiz.length} | [워크시트](${x.key}-워크시트.md) |`);
W(path.join(ROOT, "workbook", "README.md"), [
  "# 워크북", "", "장별 워크시트입니다. 각 장의 **개인 실습**, **빈칸 채우기**, **확인 퀴즈**, **과제**를 담았습니다.",
  "정답은 강사용 폴더 `instructor/answers` 에 있습니다.", "",
  "| 장 | 가이드 | 실습 | 빈칸 | 퀴즈 | 워크시트 |", "|---|---|---|---|---|---|", ...toc, "",
  "## 제출 방법", "", "1. 저장소를 포크하거나 자신의 저장소에 `my-labs/` 폴더를 만듭니다.",
  "2. 실습별 노트북(`lab2-1.ipynb` 등)과 워크시트 사본을 커밋합니다.",
  "3. 강의에서 안내한 방식(LMS 업로드 또는 PR)으로 제출합니다.", "",
  "> 이 파일들은 `node tools/docs/gen.js` 로 슬라이드 명세에서 생성됩니다. 내용을 고칠 때는 `tools/slides/decks/*.js` 를 수정한 뒤 다시 생성하세요.", "",
].join("\n"));
fs.writeFileSync(path.join(ROOT, "tools", "slides", "linemap.json"), JSON.stringify(LINEMAP, null, 0).replace(/],/g, "],\n") + "\n");
console.log("generated for", index.length, "decks");
module.exports = index;
