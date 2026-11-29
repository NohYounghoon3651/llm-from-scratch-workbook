// 워크북 PPTX 생성 엔진 (pptxgenjs, 구조화된 덱)
// 여러 텍스트 런으로 된 글머리표 문단을 지원하도록 패치한 pptxgenjs (patch-pptxgenjs.js 가 생성)
const pptxgen = require("./build/pptxgen-patched.js");
const path = require("path");

const HEX = {
  ink: "16213E", ink2: "24345C", teal: "0E9AA7", tealDark: "0B7A85", amber: "F2A541",
  coral: "E4572E", tint: "EEF5F7", tint2: "F6F8FB", gray: "5B6475", line: "D5DCE6",
  code: "1B1E2B", codeText: "E6E9F0", codeCmt: "8FBF9F", codeStr: "F2C078", codeKw: "7FD1E0",
};
const THEME = {
  name: "LLM Workbook",
  headFontFace: "Malgun Gothic",
  bodyFontFace: "Malgun Gothic",
  colors: {
    dk1: HEX.ink, lt1: "FFFFFF", dk2: HEX.ink2, lt2: HEX.tint,
    accent1: HEX.teal, accent2: HEX.amber, accent3: HEX.coral, accent4: HEX.tealDark,
    accent5: HEX.gray, accent6: HEX.line, hlink: HEX.tealDark, folHlink: HEX.gray,
  },
};
const W = 13.333, H = 7.5, MX = 0.6;
const CODE_FONT = "Courier New";

// 화면 폭 계산 (한글 2칸)
function vw(s) { let n = 0; for (const ch of s) n += /[ᄀ-ᇿ　-鿿가-힯＀-￯]/.test(ch) ? 2 : 1; return n; }
function wrapCode(code, maxCols) {
  const out = [];
  for (const raw of code.replace(/\t/g, "    ").split("\n")) {
    let line = raw;
    if (vw(line) <= maxCols) { out.push(line); continue; }
    const indent = (line.match(/^\s*/)[0] || "") + "    ";
    let first = true;
    while (vw(line) > maxCols) {
      let cut = 0, w = 0;
      const lim = first ? maxCols : maxCols;
      for (const ch of line) { const cw = vw(ch); if (w + cw > lim) break; w += cw; cut += ch.length; }
      // 공백에서 자르기 시도
      const sp = line.lastIndexOf(" ", cut);
      if (sp > indent.length + 10) cut = sp;
      out.push(line.slice(0, cut) + (first ? "" : ""));
      line = indent + line.slice(cut).replace(/^\s+/, "");
      first = false;
    }
    out.push(line);
  }
  return out;
}
const KW = /\b(def|class|return|import|from|for|in|if|else|elif|while|with|as|not|and|or|None|True|False|self|lambda|try|except|raise|assert|break|continue|pass|yield)\b/g;
function codeRuns(lines, lang, size) {
  const runs = [];
  lines.forEach((ln, i) => {
    const last = i === lines.length - 1;
    const base = { fontFace: CODE_FONT, fontSize: size, color: HEX.codeText };
    const push = (text, color, extra = {}) => runs.push({ text, options: { ...base, color, ...extra } });
    if (lang === "bash") {
      if (/^\s*#/.test(ln)) push(ln || " ", HEX.codeCmt);
      else if (/^\s*\$ /.test(ln)) { const m = ln.match(/^(\s*\$ )(.*)$/); push(m[1], HEX.amber, { bold: true }); push(m[2] || " ", HEX.codeText); }
      else if (/^\s*(>>>|PS>)/.test(ln)) push(ln, HEX.amber);
      else push(ln || " ", "B8C0D0");
    } else if (lang === "out") {
      push(ln || " ", "C9D1DF");
    } else {
      // python: 주석 분리 (문자열 안의 #는 대략 무시)
      let codePart = ln, cmt = "";
      let inS = null;
      for (let k = 0; k < ln.length; k++) {
        const c = ln[k];
        if (inS) { if (c === inS && ln[k - 1] !== "\\") inS = null; }
        else if (c === '"' || c === "'") inS = c;
        else if (c === "#") { codePart = ln.slice(0, k); cmt = ln.slice(k); break; }
      }
      // 키워드 강조
      let lastIdx = 0; let m; KW.lastIndex = 0;
      const segs = [];
      while ((m = KW.exec(codePart)) !== null) {
        if (m.index > lastIdx) segs.push([codePart.slice(lastIdx, m.index), HEX.codeText]);
        segs.push([m[0], HEX.codeKw]); lastIdx = m.index + m[0].length;
      }
      if (lastIdx < codePart.length) segs.push([codePart.slice(lastIdx), HEX.codeText]);
      if (!segs.length && !cmt) segs.push([" ", HEX.codeText]);
      segs.forEach(([t, c]) => push(t, c));
      if (cmt) push(cmt, HEX.codeCmt);
    }
    if (!last) runs[runs.length - 1].options.breakLine = true;
  });
  return runs;
}

function rich(text, base = {}) {
  // **굵게**, `코드`, [링크](url) 지원
  const parts = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\([^)\s]+\))/g;
  let i = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > i) parts.push({ text: text.slice(i, m.index), options: { ...base } });
    const t = m[0];
    if (t.startsWith("**")) parts.push({ text: t.slice(2, -2), options: { ...base, bold: true } });
    else if (t.startsWith("[")) {
      const mm = t.match(/^\[([^\]]+)\]\(([^)\s]+)\)$/);
      parts.push({ text: mm[1], options: { ...base, color: base.linkColor || HEX.tealDark, underline: { style: "sng" }, hyperlink: { url: mm[2], tooltip: mm[2] } } });
    }
    else parts.push({ text: t.slice(1, -1), options: { ...base, fontFace: CODE_FONT, color: base.codeColor || HEX.tealDark, bold: true } });
    i = m.index + t.length;
  }
  if (i < text.length) parts.push({ text: text.slice(i), options: { ...base } });
  if (!parts.length) parts.push({ text: " ", options: { ...base } });
  return parts;
}
function bulletRuns(items, base = {}, opts = {}) {
  const runs = [];
  items.forEach((it, idx) => {
    const isSub = typeof it === "string" && it.startsWith("- ");
    const t = isSub ? it.slice(2) : it;
    const r = rich(t, { ...base, fontSize: isSub ? (base.fontSize || 15) - 1 : base.fontSize });
    const para = { indentLevel: isSub ? 1 : 0, paraSpaceAfter: opts.space ?? 6 };
    if (!opts.noBullet) para.bullet = opts.numbered && !isSub ? { type: "number" } : { indent: 18 };
    r.forEach((run, k) => { run.options = { ...run.options, ...para, ...(k > 0 ? { _cont: true } : {}) }; });
    if (idx < items.length - 1) r[r.length - 1].options.breakLine = true;
    runs.push(...r);
  });
  return runs;
}
function est(items, cols) { // 대략 줄 수 추정
  return items.reduce((a, it) => a + Math.max(1, Math.ceil(vw(String(it)) / cols)), 0);
}

function buildDeck(spec, outFile, opts = {}) {
  const student = opts.variant === "student";
  const GH = require("./github").info(opts.key, spec);
  const pres = new pptxgen();
  if (opts.variant === "student") {
    const add = pres.addSlide.bind(pres);
    pres.addSlide = (o) => { const sl = add(o); sl.addNotes = () => sl; return sl; };
  }
  pres.layout = "LAYOUT_WIDE";
  pres.author = spec.author || "LLM 실습 워크북";
  pres.title = spec.title;
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  // 테마 색 대신 같은 값의 HEX 색을 직접 사용
  const C = { text1: HEX.ink, text2: HEX.ink2, background1: "FFFFFF", background2: HEX.tint };
  const footerText = `밑바닥부터 만들면서 배우는 LLM · 실습 워크북  |  ${spec.short}`;

  pres.defineSlideMaster({
    title: "COVER", background: { color: HEX.ink },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: MX, y: 2.2, w: 9.6, h: 1.6, fontSize: 40, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: MX, y: 3.95, w: 9.6, h: 1.0, fontSize: 18, color: C.background2, valign: "top", margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "SECTION", background: { color: HEX.ink2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 2.6, y: 2.55, w: 9.9, h: 1.1, fontSize: 36, bold: true, color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 2.6, y: 3.7, w: 9.9, h: 1.4, fontSize: 16, color: C.background2, valign: "top", margin: 0 }, text: "" } },
      { text: { text: footerText, options: { x: MX, y: 7.0, w: 9, h: 0.3, fontSize: 10, color: "9FB0C8", margin: 0 } } },
    ],
    slideNumber: { x: 12.2, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: "9FB0C8", align: "right" },
  });
  pres.defineSlideMaster({
    title: "CONTENT", background: { color: "FFFFFF" },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.35, w: W - 2 * MX - 1.4, h: 0.75, fontSize: 28, bold: true, color: C.text1, valign: "middle", align: "left", margin: 0 }, text: "" } },
      { text: { text: footerText, options: { x: MX, y: 7.05, w: 9, h: 0.3, fontSize: 10, color: HEX.gray, margin: 0 } } },
    ],
    slideNumber: { x: 12.2, y: 7.05, w: 0.6, h: 0.3, fontSize: 10, color: HEX.gray, align: "right" },
  });

  let section = "표지";
  let shapeN = 0;
  const on = (p) => `${p}-${++shapeN}`;

  let created = [];      // 현재 슬라이드 명세로 만든 슬라이드들
  let labelLink = null;  // 코드 패널 제목줄 링크 {text, url}
  // 슬라이드 아래쪽 GitHub 링크 줄
  function linkBar(s, items, dark) {
    const runs = [{ text: "GitHub  ", options: { fontSize: 10, bold: true, color: dark ? HEX.amber : HEX.coral } }];
    items.filter(Boolean).forEach((it, k) => {
      if (k) runs.push({ text: "   ·   ", options: { fontSize: 10, color: HEX.gray } });
      runs.push({ text: it.label + " ", options: { fontSize: 10, color: dark ? "C9D6EA" : HEX.gray } });
      runs.push({ text: it.text, options: { fontSize: 10, fontFace: CODE_FONT, color: dark ? "FFFFFF" : HEX.tealDark, underline: { style: "sng" }, hyperlink: { url: it.url, tooltip: it.url } } });
    });
    s.addText(runs, { x: MX, y: dark ? 6.62 : 6.84, w: W - 2 * MX - 0.9, h: 0.2, valign: "middle", margin: 0, isTextBox: true, fit: "shrink", objectName: on("ghlink") });
  }
  function content(title, tag) {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
    created.push(s);
    s.addText(title, { placeholder: "title" });
    if (tag) {
      const col = tag.kind === "lab" ? HEX.amber : tag.kind === "code" ? HEX.ink2 : tag.kind === "warn" ? HEX.coral : HEX.teal;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: W - MX - 1.25, y: 0.5, w: 1.25, h: 0.45, fill: { color: col }, line: { color: col }, rectRadius: 0.22, objectName: on("tag") });
      s.addText(tag.text, { x: W - MX - 1.25, y: 0.5, w: 1.25, h: 0.45, fontSize: 12, bold: true, color: tag.kind === "lab" ? HEX.ink : "FFFFFF", align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: on("tagtext") });
    }
    return s;
  }
  function codePanel(s, x, y, w, h, lines, lang, size, label) {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: HEX.code }, line: { color: HEX.code }, rectRadius: 0.08, objectName: on("codebg") });
    const top = label ? 0.38 : 0.12;
    if (label) {
      ["E4572E", "F2A541", "3DBE8B"].forEach((c, i) => s.addShape(pres.shapes.OVAL, { x: x + 0.18 + i * 0.2, y: y + 0.13, w: 0.12, h: 0.12, fill: { color: c }, line: { color: c }, objectName: on("dot") }));
      const ll = lang !== "out" && labelLink;
      s.addText(ll ? [{ text: ll.text, options: { color: "9CC9E8", underline: { style: "sng" }, hyperlink: { url: ll.url, tooltip: "GitHub에서 이 코드 보기" } } }, { text: ll.suffix || "", options: { color: "8A93A8" } }] : label,
        { x: x + 0.85, y: y + 0.06, w: w - 1.0, h: 0.26, fontSize: 10, color: "8A93A8", fontFace: CODE_FONT, margin: 0, isTextBox: true, objectName: on("codelabel") });
    }
    s.addText(codeRuns(lines, lang, size), { x: x + 0.15, y: y + top, w: w - 0.3, h: h - top - 0.1, valign: "top", margin: 0, isTextBox: true, paraSpaceAfter: 0, lineSpacingMultiple: 1.0, objectName: on("code") });
  }
  function badge(s, x, y, d, txt, fill, color) {
    s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: on("badge") });
    s.addText(String(txt), { x, y, w: d, h: d, fontSize: Math.round(d * 30), bold: true, color, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: on("badgetxt") });
  }
  function card(s, x, y, w, h, fill) {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill || HEX.tint }, line: { color: fill || HEX.tint }, rectRadius: 0.1, objectName: on("card") });
  }

  const R = {
    cover(d) {
      section = "표지";
      pres.addSection({ title: section });
      const s = pres.addSlide({ masterName: "COVER", sectionTitle: section });
      s.addText(d.kicker, { x: MX, y: 1.3, w: 9, h: 0.5, fontSize: 16, bold: true, color: HEX.amber, margin: 0, isTextBox: true, objectName: on("kicker") });
      s.addText(d.title, { placeholder: "title" });
      s.addText(d.subtitle, { placeholder: "body" });
      // 모티프: 토큰 칩
      const chips = d.chips || ["토큰", "임베딩", "어텐션", "GPT", "미세 튜닝"];
      chips.forEach((c, i) => {
        const y = 1.2 + i * 0.95;
        s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 10.6, y, w: 2.1, h: 0.62, fill: { color: i === d.hi ? HEX.amber : HEX.ink2 }, line: { color: i === d.hi ? HEX.amber : "3C4E78" }, rectRadius: 0.3, objectName: on("chip") });
        s.addText(c, { x: 10.6, y, w: 2.1, h: 0.62, fontSize: 14, bold: true, color: i === d.hi ? HEX.ink : "C9D6EA", align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: on("chiptxt") });
      });
      s.addText(d.meta, { x: MX, y: 6.2, w: 9.6, h: 0.8, fontSize: 12, color: "9FB0C8", margin: 0, valign: "top", isTextBox: true, objectName: on("meta") });
      if (d.notes) s.addNotes(d.notes);
    },
    section(d) {
      section = d.title;
      pres.addSection({ title: section });
      const s = pres.addSlide({ masterName: "SECTION", sectionTitle: section });
      badge(s, MX + 0.2, 2.6, 1.3, d.num, HEX.amber, HEX.ink);
      s.addText(d.title, { placeholder: "title" });
      s.addText(d.desc || " ", { placeholder: "body" });
      if (d.notes) s.addNotes(d.notes);
    },
    // 개념 + 오른쪽 콜아웃
    bullets(d) {
      const s = content(d.title, d.tag || { text: "개념", kind: "concept" });
      const hasSide = !!d.side;
      const bw = hasSide ? 7.6 : W - 2 * MX;
      let y = 1.35;
      if (d.lead) {
        s.addText(rich(d.lead, { fontSize: 17, color: HEX.ink, bold: false }), { x: MX, y, w: bw, h: 0.75, valign: "top", margin: 0, isTextBox: true, objectName: on("lead") });
        y += 0.85;
      }
      const lines = est(d.bullets, hasSide ? 44 : 78);
      const fs = lines > 13 ? 14 : lines > 10 ? 15 : lines > 7 ? 16 : 17;
      s.addText(bulletRuns(d.bullets, { fontSize: fs, color: HEX.ink }, { space: lines > 12 ? 4 : 8 }), { x: MX, y, w: bw, h: 6.75 - y, valign: "top", margin: 0, isTextBox: true, objectName: on("bullets") });
      if (hasSide) {
        const sx = MX + bw + 0.4, sw = W - MX - sx;
        card(s, sx, 1.35, sw, 5.3, d.side.dark ? HEX.ink : HEX.tint);
        s.addText(d.side.title, { x: sx + 0.3, y: 1.6, w: sw - 0.6, h: 0.5, fontSize: 17, bold: true, color: d.side.dark ? HEX.amber : HEX.tealDark, margin: 0, isTextBox: true, objectName: on("sidet") });
        if (d.side.big) {
          s.addText(d.side.big, { x: sx + 0.3, y: 2.15, w: sw - 0.6, h: 1.2, fontSize: 44, bold: true, color: d.side.dark ? "FFFFFF" : HEX.ink, margin: 0, isTextBox: true, objectName: on("sidebig") });
        }
        const ty = d.side.big ? 3.4 : 2.2;
        const items = Array.isArray(d.side.text) ? d.side.text : [d.side.text];
        s.addText(bulletRuns(items, { fontSize: 14, color: d.side.dark ? "DCE4F0" : HEX.ink, codeColor: d.side.dark ? HEX.amber : HEX.tealDark }, { noBullet: items.length === 1, space: 6 }), { x: sx + 0.3, y: ty, w: sw - 0.6, h: 6.4 - ty, valign: "top", margin: 0, isTextBox: true, objectName: on("sidetext") });
      }
      if (d.notes) s.addNotes(d.notes);
    },
    cards(d) {
      const s = content(d.title, d.tag || { text: "개념", kind: "concept" });
      const n = d.cards.length;
      const cols = d.cols || (n <= 3 ? n : n === 4 ? 2 : 3);
      const rows = Math.ceil(n / cols);
      let top = 1.35;
      if (d.lead) { s.addText(rich(d.lead, { fontSize: 16, color: HEX.ink }), { x: MX, y: top, w: W - 2 * MX, h: 0.6, margin: 0, valign: "top", isTextBox: true, objectName: on("lead") }); top += 0.7; }
      const gap = 0.3, cw = (W - 2 * MX - gap * (cols - 1)) / cols, ch = (6.75 - top - gap * (rows - 1)) / rows;
      d.cards.forEach((c, i) => {
        const x = MX + (i % cols) * (cw + gap), y = top + Math.floor(i / cols) * (ch + gap);
        card(s, x, y, cw, ch, HEX.tint);
        badge(s, x + 0.25, y + 0.25, 0.55, c.icon || i + 1, i % 2 ? HEX.amber : HEX.teal, i % 2 ? HEX.ink : "FFFFFF");
        s.addText(rich(c.h, { fontSize: 17, bold: true, color: HEX.ink }), { x: x + 0.95, y: y + 0.22, w: cw - 1.15, h: 0.6, valign: "middle", margin: 0, isTextBox: true, objectName: on("cardh") });
        const items = Array.isArray(c.t) ? c.t : [c.t];
        const nl = est(items, Math.floor(cw * 6)); const fs = ch < 2 ? 13 : nl > 6 ? 13 : nl > 4 ? 14 : 15;
        s.addText(bulletRuns(items, { fontSize: fs, color: HEX.ink }, { noBullet: items.length === 1, space: 4 }), { x: x + 0.3, y: y + 0.95, w: cw - 0.6, h: ch - 1.1, valign: "top", margin: 0, isTextBox: true, objectName: on("cardt") });
      });
      if (d.notes) s.addNotes(d.notes);
    },
    steps(d) {
      const s = content(d.title, d.tag || { text: "흐름", kind: "concept" });
      const n = d.steps.length;
      let top = 1.4;
      if (d.lead) { s.addText(rich(d.lead, { fontSize: 16, color: HEX.ink }), { x: MX, y: top, w: W - 2 * MX, h: 0.6, margin: 0, isTextBox: true, valign: "top", objectName: on("lead") }); top += 0.75; }
      const gap = 0.35, cw = (W - 2 * MX - gap * (n - 1)) / n, ch = 6.7 - top - (d.foot ? 0.9 : 0);
      d.steps.forEach((st, i) => {
        const x = MX + i * (cw + gap);
        card(s, x, top, cw, ch, i % 2 ? HEX.tint2 : HEX.tint);
        badge(s, x + cw / 2 - 0.33, top + 0.25, 0.66, i + 1, HEX.teal, "FFFFFF");
        s.addText(rich(st.h, { fontSize: n > 4 ? 15 : 17, bold: true, color: HEX.ink }), { x: x + 0.15, y: top + 1.0, w: cw - 0.3, h: 0.7, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: on("steph") });
        const items = Array.isArray(st.t) ? st.t : [st.t];
        s.addText(bulletRuns(items, { fontSize: n > 4 ? 12 : 14, color: HEX.ink }, { noBullet: items.length === 1, space: 4 }), { x: x + 0.2, y: top + 1.8, w: cw - 0.4, h: ch - 1.95, valign: "top", margin: 0, isTextBox: true, objectName: on("stept") });
        if (i < n - 1) s.addShape(pres.shapes.RIGHT_TRIANGLE ? pres.shapes.ISOSCELES_TRIANGLE : pres.shapes.ISOSCELES_TRIANGLE, { x: x + cw + 0.08, y: top + 0.42, w: 0.2, h: 0.3, rotate: 90, fill: { color: HEX.amber }, line: { color: HEX.amber }, objectName: on("arrow") });
      });
      if (d.foot) {
        card(s, MX, 6.7 - 0.75, W - 2 * MX, 0.7, HEX.ink);
        s.addText(rich(d.foot, { fontSize: 14, color: "FFFFFF", codeColor: HEX.amber }), { x: MX + 0.3, y: 6.7 - 0.75, w: W - 2 * MX - 0.6, h: 0.7, valign: "middle", margin: 0, isTextBox: true, objectName: on("foot") });
      }
      if (d.notes) s.addNotes(d.notes);
    },
    // 코드 + 설명 (자동 분할)
    code(d) {
      const lang = d.lang || "py";
      const full = !d.points || d.points.length === 0;
      const cw = full ? W - 2 * MX : 7.9;
      const top = d.desc ? 1.95 : 1.35;
      let size, lines, maxL;
      for (size of (d.size ? [d.size] : [14, 13, 12, 11, 10])) {
        const cols = Math.floor((cw - 0.3) / (size * 0.6 / 72)) - 1;
        lines = wrapCode(d.code.replace(/\s+$/, ""), cols);
        maxL = d.maxLines || Math.floor((6.8 - top - 0.5) / (size * 1.2 / 72));
        if (lines.length <= maxL) break;
      }
      if (lines.length > maxL && !d.size) { // 분할 시에는 11pt로 균형 분할
        size = 11; lines = wrapCode(d.code.replace(/\s+$/, ""), Math.floor((cw - 0.3) / (size * 0.6 / 72)) - 1);
        maxL = Math.floor((6.8 - top - 0.5) / (size * 1.2 / 72));
      }
      const nch = Math.ceil(lines.length / maxL), per = Math.ceil(lines.length / nch);
      const chunks = [];
      for (let i = 0; i < lines.length; i += per) chunks.push(lines.slice(i, i + per));
      chunks.forEach((chunk, ci) => {
        const ttl = d.title + (chunks.length > 1 ? ` (${ci + 1}/${chunks.length})` : "");
        const s = content(ttl, d.tag || { text: lang === "bash" ? "터미널" : "코드", kind: "code" });
        if (d.desc) s.addText(rich(d.desc, { fontSize: 15, color: HEX.ink }), { x: MX, y: 1.3, w: W - 2 * MX, h: 0.55, valign: "middle", margin: 0, isTextBox: true, objectName: on("desc") });
        const ph = Math.min(6.8 - top, chunk.length * size * 1.2 / 72 + 0.6);
        codePanel(s, MX, top, cw, Math.max(ph, 1.2), chunk, lang, size, d.file || (lang === "bash" ? "terminal — WSL2 Ubuntu" : "python"));
        if (!full) {
          const px = MX + cw + 0.35, pw = W - MX - px;
          const pts = d.points;
          const ch2 = Math.max(Math.max(ph, 1.2), Math.min(6.8 - top, 0.9 + est(d.points, 26) * 0.27));
          card(s, px, top, pw, ch2, HEX.tint);
          s.addText(ci === 0 ? (d.pointsTitle || "코드 읽기 포인트") : "계속 확인할 점", { x: px + 0.25, y: top + 0.2, w: pw - 0.5, h: 0.4, fontSize: 15, bold: true, color: HEX.tealDark, margin: 0, isTextBox: true, objectName: on("pt") });
          const shown = ci === 0 ? pts : (d.points2 || pts);
          const L = est(shown, 26);
          s.addText(bulletRuns(shown, { fontSize: L > 16 ? 12 : 13, color: HEX.ink }, { space: 5 }), { x: px + 0.25, y: top + 0.7, w: pw - 0.5, h: ch2 - 0.85, valign: "top", margin: 0, isTextBox: true, objectName: on("pts") });
        }
        if (d.notes) s.addNotes(d.notes);
      });
    },
    // 코드와 출력 나란히
    codeout(d) {
      const s = content(d.title, d.tag || { text: "코드", kind: "code" });
      let top = 1.35;
      if (d.desc) { s.addText(rich(d.desc, { fontSize: 15, color: HEX.ink }), { x: MX, y: 1.3, w: W - 2 * MX, h: 0.55, valign: "middle", margin: 0, isTextBox: true, objectName: on("desc") }); top = 1.95; }
      const w1 = d.split || 6.9, w2 = W - 2 * MX - w1 - 0.3;
      const avail = 6.8 - top;
      let size, l1, l2;
      for (size of (d.size ? [d.size] : [13, 12, 11, 10, 9])) {
        l1 = wrapCode(d.code.replace(/\s+$/, ""), Math.floor((w1 - 0.3) / (size * 0.6 / 72)) - 1);
        l2 = wrapCode(d.out.replace(/\s+$/, ""), Math.floor((w2 - 0.3) / (size * 0.6 / 72)) - 1);
        if (l1.length * size * 1.2 / 72 + 0.5 <= avail) break;
      }
      codePanel(s, MX, top, w1, avail, l1, d.lang || "py", size, d.file || "python");
      s.addText("실행 결과 (예시)", { x: MX + w1 + 0.3, y: top, w: w2, h: 0.35, fontSize: 13, bold: true, color: HEX.tealDark, margin: 0, isTextBox: true, objectName: on("outh") });
      const ohMax = avail - 0.45 - (d.check ? 1.35 : 0);
      let osize = size;
      while (osize > 9 && l2.length * osize * 1.2 / 72 + 0.3 > ohMax) { osize -= 1; l2 = wrapCode(d.out.replace(/\s+$/, ""), Math.floor((w2 - 0.3) / (osize * 0.6 / 72)) - 1); }
      const oh = Math.min(ohMax, l2.length * osize * 1.2 / 72 + 0.4);
      codePanel(s, MX + w1 + 0.3, top + 0.45, w2, Math.max(oh, 0.8), l2, "out", osize, null);
      if (d.check) {
        const cy = top + 0.45 + Math.max(oh, 0.8) + 0.25;
        card(s, MX + w1 + 0.3, cy, w2, 6.8 - cy, "FFF4E0");
        s.addText(rich("✔ " + d.check, { fontSize: 13, color: HEX.ink }), { x: MX + w1 + 0.5, y: cy + 0.1, w: w2 - 0.4, h: 6.8 - cy - 0.2, valign: "top", margin: 0, isTextBox: true, objectName: on("check") });
      }
      if (d.notes) s.addNotes(d.notes);
    },
    table(d) {
      const s = content(d.title, d.tag || { text: "정리", kind: "concept" });
      let top = 1.35;
      if (d.lead) { s.addText(rich(d.lead, { fontSize: 15, color: HEX.ink }), { x: MX, y: top, w: W - 2 * MX, h: 0.55, valign: "middle", margin: 0, isTextBox: true, objectName: on("lead") }); top += 0.65; }
      const fs = d.size || (d.rows.length > 7 ? 13 : d.rows.length > 5 ? 14 : 15);
      const rows = [d.head.map((h) => ({ text: h, options: { bold: true, color: "FFFFFF", fill: { color: HEX.ink }, fontSize: fs + 1, valign: "middle" } }))];
      d.rows.forEach((r, ri) => rows.push(r.map((c, ci) => ({ text: rich(String(c), { fontSize: fs, color: HEX.ink, bold: ci === 0 }), options: { fill: { color: ri % 2 ? "FFFFFF" : HEX.tint2 }, valign: "middle" } }))));
      s.addTable(rows, { x: MX, y: top, w: W - 2 * MX, colW: d.colW, fontSize: fs, border: { type: "solid", pt: 0.75, color: HEX.line }, margin: [0.06, 0.1, 0.06, 0.1], autoPage: false, objectName: on("table") });
      if (d.note) s.addText(rich(d.note, { fontSize: 12, color: HEX.gray }), { x: MX, y: 6.45, w: W - 2 * MX, h: 0.45, margin: 0, valign: "middle", isTextBox: true, objectName: on("note") });
      if (d.notes) s.addNotes(d.notes);
    },

    // ---------- 확장 슬라이드 유형 ----------
    // 수식 + 기호 풀이
    formula(d) {
      const s = content(d.title, d.tag || { text: "수식", kind: "concept" });
      let y = 1.35;
      if (d.lead) { s.addText(rich(d.lead, { fontSize: 16, color: HEX.ink }), { x: MX, y, w: W - 2 * MX, h: 0.6, valign: "top", margin: 0, isTextBox: true, objectName: on("lead") }); y += 0.7; }
      const eqs = d.eqs || [];
      const eh = Math.min(1.0, 2.6 / Math.max(1, eqs.length));
      card(s, MX, y, W - 2 * MX, eh * eqs.length + 0.3, HEX.ink);
      eqs.forEach((e, i) => {
        s.addText(e.eq, { x: MX + 0.35, y: y + 0.15 + i * eh, w: 7.2, h: eh, fontSize: eh > 0.8 ? 22 : 18, fontFace: CODE_FONT, color: "FFFFFF", valign: "middle", margin: 0, isTextBox: true, objectName: on("eq") });
        if (e.note) s.addText(rich(e.note, { fontSize: 13, color: "C9D6EA", codeColor: HEX.amber }), { x: MX + 7.7, y: y + 0.15 + i * eh, w: W - 2 * MX - 8.0, h: eh, valign: "middle", margin: 0, isTextBox: true, objectName: on("eqn") });
      });
      y += eh * eqs.length + 0.5;
      if (d.vars) {
        const fs = d.vars.length > 6 ? 12 : 14;
        const rows = [[{ text: "기호", options: { bold: true, color: "FFFFFF", fill: { color: HEX.teal } } }, { text: "의미", options: { bold: true, color: "FFFFFF", fill: { color: HEX.teal } } }],
          ...d.vars.map((v, i) => [{ text: v[0], options: { fontFace: CODE_FONT, bold: true, color: HEX.tealDark, fill: { color: i % 2 ? "FFFFFF" : HEX.tint2 } } }, { text: rich(v[1], { fontSize: fs, color: HEX.ink }), options: { fill: { color: i % 2 ? "FFFFFF" : HEX.tint2 } } }])];
        s.addTable(rows, { x: MX, y, w: d.bullets ? 6.6 : W - 2 * MX, colW: d.bullets ? [1.8, 4.8] : [2.4, W - 2 * MX - 2.4], fontSize: fs, border: { type: "solid", pt: 0.5, color: HEX.line }, margin: [0.04, 0.1, 0.04, 0.1], objectName: on("vars") });
      }
      if (d.bullets) {
        const bx = d.vars ? MX + 6.9 : MX, bw = W - MX - bx;
        s.addText(bulletRuns(d.bullets, { fontSize: 14, color: HEX.ink }, { space: 6 }), { x: bx, y, w: bw, h: 6.75 - y, valign: "top", margin: 0, isTextBox: true, objectName: on("fb") });
      }
      if (d.notes) s.addNotes(d.notes);
    },
    // 단계별 유도 (한 줄씩 나타나는 여러 장)
    deriv(d) {
      const n = d.lines.length;
      const frames = d.all ? [n] : Array.from({ length: n }, (_, k) => k + 1);
      frames.forEach((k) => {
        const s = content(d.title + (frames.length > 1 ? `  (${k}/${n})` : ""), d.tag || { text: "유도", kind: "concept" });
        let y = 1.35;
        if (d.lead) { s.addText(rich(d.lead, { fontSize: 15, color: HEX.ink }), { x: MX, y, w: W - 2 * MX, h: 0.55, valign: "top", margin: 0, isTextBox: true, objectName: on("lead") }); y += 0.65; }
        const say0 = d.lines[k - 1] && d.lines[k - 1].say;
        const expl = !d.all && say0 ? say0.replace(/^\[강의 대본\]\s*/, "") : null;
        const bottom = expl ? 5.55 : 6.7;
        const lh = Math.min(0.85, (bottom - y) / n);
        d.lines.slice(0, k).forEach((ln, i) => {
          const cur = i === k - 1 && !d.all;
          card(s, MX, y + i * lh, W - 2 * MX, lh - 0.08, cur ? "FFF4E0" : HEX.tint2);
          badge(s, MX + 0.12, y + i * lh + (lh - 0.08) / 2 - 0.2, 0.4, i + 1, cur ? HEX.amber : HEX.teal, cur ? HEX.ink : "FFFFFF");
          s.addText(ln.eq, { x: MX + 0.7, y: y + i * lh, w: 6.3, h: lh - 0.08, fontSize: lh > 0.7 ? 17 : 14, fontFace: CODE_FONT, color: HEX.ink, bold: cur, valign: "middle", margin: 0, isTextBox: true, objectName: on("dl") });
          s.addText(rich(ln.why || "", { fontSize: lh > 0.7 ? 14 : 12, color: HEX.gray }), { x: MX + 7.15, y: y + i * lh, w: W - 2 * MX - 7.3, h: lh - 0.08, valign: "middle", margin: 0, isTextBox: true, objectName: on("dw") });
        });
        if (expl) {
          card(s, MX, 5.7, W - 2 * MX, 1.0, HEX.ink);
          s.addText([{ text: `${k}단계  `, options: { bold: true, color: HEX.amber, fontSize: 14 } }, ...rich(expl, { fontSize: 14, color: "FFFFFF", codeColor: HEX.amber })], { x: MX + 0.3, y: 5.7, w: W - 2 * MX - 0.6, h: 1.0, valign: "middle", margin: 0, isTextBox: true, objectName: on("dexp") });
        }
        const say = (d.lines[k - 1] && d.lines[k - 1].say) || d.notes;
        if (say) s.addNotes(say);
      });
    },
    // 숫자 격자(행렬) — frames 로 강조 위치를 바꿔 가며 여러 장
    grid(d) {
      const frames = d.frames || [{}];
      frames.forEach((f, fi) => {
        const s = content(d.title + (frames.length > 1 ? `  (${fi + 1}/${frames.length})` : ""), d.tag || { text: "그림", kind: "concept" });
        let y = 1.35;
        const lead = f.lead || d.lead;
        if (lead) { s.addText(rich(lead, { fontSize: 15, color: HEX.ink }), { x: MX, y, w: W - 2 * MX, h: 0.55, valign: "top", margin: 0, isTextBox: true, objectName: on("lead") }); y += 0.65; }
        const data = f.data || d.data;
        const R = data.length, C = data[0].length;
        const gw = d.side || f.text ? 7.4 : W - 2 * MX;
        const lw = d.rowLabels ? 1.3 : 0, th = d.colLabels ? 0.4 : 0;
        const cw = d.wide ? (gw - lw) / C : Math.min(1.25, (gw - lw) / C), ch = Math.min(0.62, (6.6 - y - th) / R);
        const fs = d.wide ? (d.fs || 12) : Math.max(9, Math.min(16, Math.floor(cw * 13)));
        const hl = new Set((f.hl || []).map((p) => p.join(",")));
        const dim = f.dim || [];
        (d.colLabels || []).forEach((t, c) => s.addText(String(t), { x: MX + lw + c * cw, y, w: cw, h: th, fontSize: Math.min(13, fs), bold: true, color: f.hlCol === c ? HEX.coral : HEX.tealDark, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: on("gcl") }));
        data.forEach((row, r) => {
          if (d.rowLabels) s.addText(String(d.rowLabels[r]), { x: MX, y: y + th + r * ch, w: lw - 0.1, h: ch, fontSize: Math.min(13, fs), bold: true, color: f.hlRow === r ? HEX.coral : HEX.tealDark, align: "right", valign: "middle", margin: 0, isTextBox: true, objectName: on("grl") });
          row.forEach((v, c) => {
            const key = r + "," + c, on1 = hl.has(key) || f.hlRow === r || f.hlCol === c;
            const isDim = dim.some((p) => p[0] === r && p[1] === c) || (f.mask && c > r);
            s.addShape(pres.shapes.RECTANGLE, { x: MX + lw + c * cw, y: y + th + r * ch, w: cw - 0.04, h: ch - 0.04, fill: { color: isDim ? "D9DDE3" : on1 ? (hl.has(key) ? HEX.amber : "FFE7C2") : r % 2 ? "FFFFFF" : HEX.tint2 }, line: { color: HEX.line, width: 0.5 }, objectName: on("gc") });
            const txt = typeof v === "number" ? (d.fmt ? v.toFixed(d.fmt) : String(v)) : String(v);
            s.addText(txt, { x: MX + lw + c * cw, y: y + th + r * ch, w: cw - 0.04, h: ch - 0.04, fontSize: fs, fontFace: CODE_FONT, color: isDim ? "8A93A8" : HEX.ink, bold: hl.has(key), align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: on("gt") });
          });
        });
        const side = f.text || d.side;
        if (side) {
          const sx = MX + gw + 0.35, sw = W - MX - sx;
          card(s, sx, 1.35, sw, 5.35, HEX.tint);
          const items = Array.isArray(side) ? side : [side];
          s.addText(bulletRuns(items, { fontSize: 14, color: HEX.ink }, { noBullet: items.length === 1, space: 6 }), { x: sx + 0.25, y: 1.55, w: sw - 0.5, h: 5.0, valign: "top", margin: 0, isTextBox: true, objectName: on("gs") });
        }
        if (f.say || d.notes) s.addNotes(f.say || d.notes);
      });
    },
    // 상자-화살표 흐름도 — frames 로 현재 단계를 강조하며 여러 장
    flow(d) {
      const nodes = d.nodes, n = nodes.length;
      const frames = d.frames || [{ hl: -1 }];
      const vertical = d.vertical || n > 6;
      frames.forEach((f, fi) => {
        const s = content(d.title + (frames.length > 1 ? `  (${fi + 1}/${frames.length})` : ""), d.tag || { text: "구조", kind: "concept" });
        let y = 1.35;
        if (d.lead) { s.addText(rich(d.lead, { fontSize: 15, color: HEX.ink }), { x: MX, y, w: W - 2 * MX, h: 0.55, valign: "top", margin: 0, isTextBox: true, objectName: on("lead") }); y += 0.65; }
        const hasText = !!f.text;
        const aw = hasText ? 7.3 : W - 2 * MX;
        nodes.forEach((nd, i) => {
          const on1 = i === f.hl || (f.hls || []).includes(i), done = f.hl > i && !d.noDone;
          let x, yy, w, h;
          if (vertical) { h = Math.min(0.62, (6.7 - y) / n - 0.12); w = aw; x = MX; yy = y + i * (h + 0.12); }
          else { w = (aw - 0.3 * (n - 1)) / n; h = 1.6; x = MX + i * (w + 0.3); yy = y + 0.6; }
          s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: yy, w, h, rectRadius: 0.08, fill: { color: on1 ? HEX.amber : done ? HEX.teal : nd.dark ? HEX.ink : HEX.tint }, line: { color: on1 ? HEX.coral : HEX.line, width: on1 ? 2 : 0.75 }, objectName: on("fn") });
          const light = on1 ? HEX.ink : done || nd.dark ? "FFFFFF" : HEX.ink;
          s.addText([{ text: nd.t, options: { bold: true, fontSize: vertical ? 14 : 15, color: light, breakLine: !!nd.sub } }, ...(nd.sub ? [{ text: nd.sub, options: { fontSize: vertical ? 11 : 12, color: light, fontFace: CODE_FONT } }] : [])],
            { x: x + 0.1, y: yy, w: w - 0.2, h, align: vertical ? "left" : "center", valign: "middle", margin: vertical ? [0, 0, 0, 6] : 0, isTextBox: true, objectName: on("fnt") });
          if (i < n - 1) {
            if (vertical) s.addShape(pres.shapes.ISOSCELES_TRIANGLE, { x: x + w / 2 - 0.1, y: yy + h + 0.01, w: 0.2, h: 0.1, rotate: 180, fill: { color: HEX.gray }, line: { color: HEX.gray }, objectName: on("fa") });
            else s.addShape(pres.shapes.ISOSCELES_TRIANGLE, { x: x + w + 0.06, y: yy + h / 2 - 0.12, w: 0.18, h: 0.24, rotate: 90, fill: { color: HEX.amber }, line: { color: HEX.amber }, objectName: on("fa") });
          }
        });
        if (!vertical && d.below) s.addText(bulletRuns(d.below, { fontSize: 14, color: HEX.ink }, { space: 6 }), { x: MX, y: y + 2.5, w: aw, h: 6.7 - y - 2.5, valign: "top", margin: 0, isTextBox: true, objectName: on("fbw") });
        if (hasText) {
          const sx = MX + aw + 0.35, sw = W - MX - sx;
          card(s, sx, 1.35, sw, 5.35, HEX.tint);
          const items = Array.isArray(f.text) ? f.text : [f.text];
          if (f.h) s.addText(f.h, { x: sx + 0.25, y: 1.5, w: sw - 0.5, h: 0.45, fontSize: 16, bold: true, color: HEX.tealDark, margin: 0, isTextBox: true, objectName: on("fth") });
          s.addText(bulletRuns(items, { fontSize: 14, color: HEX.ink }, { noBullet: items.length === 1, space: 6 }), { x: sx + 0.25, y: f.h ? 2.0 : 1.55, w: sw - 0.5, h: f.h ? 4.6 : 5.0, valign: "top", margin: 0, isTextBox: true, objectName: on("ft") });
        }
        if (f.say || d.notes) s.addNotes(f.say || d.notes);
      });
    },
    // 연습문제 (정답은 강사용 노트)
    exercise(d) {
      const s = content(`연습 ${d.id}. ${d.title}`, { text: d.level || "연습", kind: "lab" });
      card(s, MX, 1.35, W - 2 * MX, 0.08, HEX.amber);
      const q = Array.isArray(d.q) ? d.q : [d.q];
      s.addText(bulletRuns(q, { fontSize: 16, color: HEX.ink }, { noBullet: q.length === 1, space: 8 }), { x: MX, y: 1.6, w: d.hint ? 7.9 : W - 2 * MX, h: 2.6, valign: "top", margin: 0, isTextBox: true, objectName: on("exq") });
      if (d.code) codePanel(s, MX, 4.25, d.hint ? 7.9 : W - 2 * MX, 2.45, d.code.split("\n"), "py", d.code.split("\n").length > 9 ? 10 : 12, "문제 코드");
      else { card(s, MX, 4.3, d.hint ? 7.9 : W - 2 * MX, 2.4, "FFFFFF"); s.addShape(pres.shapes.RECTANGLE, { x: MX, y: 4.3, w: d.hint ? 7.9 : W - 2 * MX, h: 2.4, fill: { color: "FFFFFF" }, line: { color: HEX.line, dashType: "dash" }, objectName: on("ans") }); s.addText("풀이", { x: MX + 0.2, y: 4.4, w: 2, h: 0.35, fontSize: 12, color: HEX.gray, margin: 0, isTextBox: true, objectName: on("ansl") }); }
      if (d.hint) {
        const hx = MX + 8.2, hw = W - MX - hx;
        card(s, hx, 1.6, hw, 5.1, "FFF4E0");
        s.addText("💡 힌트", { x: hx + 0.25, y: 1.75, w: hw - 0.5, h: 0.4, fontSize: 15, bold: true, color: HEX.coral, margin: 0, isTextBox: true, objectName: on("hh") });
        const hs = Array.isArray(d.hint) ? d.hint : [d.hint];
        s.addText(bulletRuns(hs, { fontSize: 13, color: HEX.ink }, { space: 6 }), { x: hx + 0.25, y: 2.2, w: hw - 0.5, h: 4.4, valign: "top", margin: 0, isTextBox: true, objectName: on("ht") });
      }
      if (!student) s.addNotes("[정답과 해설]\n" + d.answer + (d.notes ? "\n\n[강의 진행]\n" + d.notes : ""));
    },
    // 개인 실습
    lab(d) {
      const s = content(`실습 ${d.id}  ${d.title}`, { text: "개인 실습", kind: "lab" });
      card(s, MX, 1.3, W - 2 * MX, 0.75, "FFF4E0");
      s.addText(rich(`🎯 목표  ${d.goal}`, { fontSize: 15, color: HEX.ink }), { x: MX + 0.25, y: 1.3, w: W - 2 * MX - 0.5, h: 0.75, valign: "middle", margin: 0, isTextBox: true, objectName: on("goal") });
      const lw = 7.4, rx = MX + lw + 0.35, rw = W - MX - rx;
      s.addText("진행 단계", { x: MX, y: 2.25, w: lw, h: 0.4, fontSize: 16, bold: true, color: HEX.tealDark, margin: 0, isTextBox: true, objectName: on("sh") });
      const L = est(d.steps, 50);
      s.addText(bulletRuns(d.steps, { fontSize: L > 14 ? 13 : 14, color: HEX.ink }, { numbered: true, space: 5 }), { x: MX, y: 2.7, w: lw, h: 4.1, valign: "top", margin: 0, isTextBox: true, objectName: on("steps") });
      card(s, rx, 2.25, rw, 4.55, HEX.tint);
      s.addText("✅ 확인 체크리스트", { x: rx + 0.25, y: 2.4, w: rw - 0.5, h: 0.4, fontSize: 15, bold: true, color: HEX.tealDark, margin: 0, isTextBox: true, objectName: on("ch") });
      const checks = d.check.map((c) => "☐ " + c);
      s.addText(bulletRuns(checks, { fontSize: 13, color: HEX.ink }, { noBullet: true, space: 6 }), { x: rx + 0.25, y: 2.9, w: rw - 0.5, h: d.submit ? 2.6 : 3.7, valign: "top", margin: 0, isTextBox: true, objectName: on("checks") });
      if (d.submit) {
        s.addText(rich("📤 제출물  " + d.submit, { fontSize: 12, color: HEX.ink, bold: false }), { x: rx + 0.25, y: 5.6, w: rw - 0.5, h: 1.05, valign: "top", margin: 0, isTextBox: true, objectName: on("submit") });
      }
      if (!student) s.addNotes("[강사용 해설]\n" + (d.answer || "학생별 결과를 확인하세요."));
    },
    // 빈칸 채우기
    fill(d) {
      const s = content(`실습 ${d.id}  ${d.title}`, { text: "빈칸 채우기", kind: "lab" });
      s.addText(rich(d.desc, { fontSize: 15, color: HEX.ink }), { x: MX, y: 1.3, w: W - 2 * MX, h: 0.6, valign: "middle", margin: 0, isTextBox: true, objectName: on("desc") });
      const cw = 8.3;
      let size, lines;
      for (size of (d.size ? [d.size] : [13, 12, 11, 10, 9])) {
        lines = wrapCode(d.code.replace(/\s+$/, ""), Math.floor((cw - 0.3) / (size * 0.6 / 72)) - 1);
        if (lines.length * size * 1.2 / 72 + 0.5 <= 4.8) break;
      }
      codePanel(s, MX, 2.0, cw, 4.8, lines, "py", size, d.file || "빈칸 ____ 을 채우세요");
      const px = MX + cw + 0.35, pw = W - MX - px;
      card(s, px, 2.0, pw, 4.8, "FFF4E0");
      s.addText("💡 힌트", { x: px + 0.25, y: 2.15, w: pw - 0.5, h: 0.4, fontSize: 15, bold: true, color: HEX.coral, margin: 0, isTextBox: true, objectName: on("hh") });
      s.addText(bulletRuns(d.hints, { fontSize: 13, color: HEX.ink }, { space: 6 }), { x: px + 0.25, y: 2.65, w: pw - 0.5, h: 4.0, valign: "top", margin: 0, isTextBox: true, objectName: on("hints") });
      if (!student) s.addNotes("[정답]\n" + d.answer);
    },
    quiz(d) {
      const s = content(d.title || "개념 점검 퀴즈", { text: "퀴즈", kind: "lab" });
      const n = d.qs.length;
      const cols = 2, rows = Math.ceil(n / cols), gap = 0.25;
      const cw = (W - 2 * MX - gap) / cols, ch = (6.8 - 1.35 - gap * (rows - 1)) / rows;
      d.qs.forEach((q, i) => {
        const x = MX + (i % cols) * (cw + gap), y = 1.35 + Math.floor(i / cols) * (ch + gap);
        card(s, x, y, cw, ch, i % 2 ? HEX.tint2 : HEX.tint);
        badge(s, x + 0.2, y + 0.2, 0.5, "Q" + (i + 1), HEX.ink, "FFFFFF");
        s.addText(rich(q.q, { fontSize: n > 4 ? 14 : 15, color: HEX.ink }), { x: x + 0.85, y: y + 0.2, w: cw - 1.05, h: ch - 0.7, valign: "top", margin: 0, isTextBox: true, objectName: on("q") });
        s.addText("답:", { x: x + 0.85, y: y + ch - 0.45, w: 1, h: 0.3, fontSize: 12, bold: true, color: HEX.gray, margin: 0, isTextBox: true, objectName: on("ans") });
        s.addShape(pres.shapes.LINE, { x: x + 1.25, y: y + ch - 0.2, w: cw - 1.5, h: 0, line: { color: HEX.line, width: 1 }, objectName: on("ansline") });
      });
      if (!student) s.addNotes("[퀴즈 정답]\n" + d.qs.map((q, i) => `Q${i + 1}. ${q.a}`).join("\n"));
    },
    trouble(d) {
      R.table({ title: d.title || "자주 만나는 오류와 해결", tag: { text: "트러블슈팅", kind: "warn" }, head: ["증상 / 오류 메시지", "원인", "해결 방법"], rows: d.rows, colW: [4.0, 3.4, W - 2 * MX - 7.4], size: d.size || 12, note: d.note, notes: d.notes });
    },
    // 수직 스택 다이어그램 (모델 구조)
    stack(d) {
      const s = content(d.title, d.tag || { text: "구조", kind: "concept" });
      const n = d.layers.length;
      const sx = MX + (d.repeat ? 0.6 : 0.2), sw = 5.4 - (d.repeat ? 0.4 : 0), top = 1.35, bh = Math.min(0.62, (5.4 - 0.15 * (n - 1)) / n);
      d.layers.forEach((L, i) => {
        const y = top + i * (bh + 0.15);
        const fill = L.hi ? HEX.amber : L.dark ? HEX.ink : HEX.tint;
        s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: sx, y, w: sw, h: bh, fill: { color: fill }, line: { color: L.dark ? HEX.ink : HEX.teal, width: 1 }, rectRadius: 0.08, objectName: on("layer") });
        s.addText(rich(L.name, { fontSize: 14, bold: true, color: L.dark ? "FFFFFF" : HEX.ink, codeColor: L.dark ? HEX.amber : HEX.tealDark }), { x: sx + 0.15, y, w: sw - 0.3, h: bh, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: on("layername") });
        if (L.shape) s.addText(L.shape, { x: sx + sw + 0.15, y, w: 2.2, h: bh, fontSize: 11, color: HEX.gray, fontFace: CODE_FONT, valign: "middle", margin: 0, isTextBox: true, objectName: on("shape") });
      });
      if (d.repeat) {
        const [a, b] = d.repeat.range;
        const y1 = top + a * (bh + 0.15) - 0.07, y2 = top + b * (bh + 0.15) + bh + 0.07;
        s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: sx - 0.12, y: y1, w: sw + 0.24, h: y2 - y1, fill: { color: "FFFFFF", transparency: 100 }, line: { color: HEX.coral, width: 2, dashType: "dash" }, rectRadius: 0.1, objectName: on("repeat") });
        const lh = y2 - y1;
        s.addText(d.repeat.label, { x: sx - 0.45 - lh / 2 + 0.15, y: y1 + lh / 2 - 0.15, w: lh, h: 0.3, rotate: 270, fontSize: 11, bold: true, color: HEX.coral, align: "center", margin: 0, isTextBox: true, objectName: on("replabel") });
      }
      const px = 8.4, pw = W - MX - px;
      card(s, px, 1.35, pw, 5.4, HEX.tint);
      s.addText(d.sideTitle || "핵심 포인트", { x: px + 0.25, y: 1.55, w: pw - 0.5, h: 0.4, fontSize: 16, bold: true, color: HEX.tealDark, margin: 0, isTextBox: true, objectName: on("st") });
      s.addText(bulletRuns(d.points, { fontSize: 13, color: HEX.ink }, { space: 6 }), { x: px + 0.25, y: 2.05, w: pw - 0.5, h: 4.5, valign: "top", margin: 0, isTextBox: true, objectName: on("sp") });
      if (d.notes) s.addNotes(d.notes);
    },
    // 행렬/텐서 크기 추적
    shapes(d) {
      const s = content(d.title, d.tag || { text: "텐서 크기", kind: "concept" });
      if (d.lead) s.addText(rich(d.lead, { fontSize: 15, color: HEX.ink }), { x: MX, y: 1.3, w: W - 2 * MX, h: 0.55, valign: "middle", margin: 0, isTextBox: true, objectName: on("lead") });
      const n = d.flow.length, top = 2.1, gap = 0.22;
      const bw = (W - 2 * MX - gap * (n - 1)) / n;
      d.flow.forEach((f, i) => {
        const x = MX + i * (bw + gap);
        s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: top, w: bw, h: 1.5, fill: { color: i % 2 ? HEX.ink : HEX.teal }, line: { color: i % 2 ? HEX.ink : HEX.teal }, rectRadius: 0.1, objectName: on("fbox") });
        s.addText(f.op, { x: x + 0.08, y: top + 0.1, w: bw - 0.16, h: 0.55, fontSize: 13, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: on("fop") });
        s.addText(f.shape, { x: x + 0.08, y: top + 0.7, w: bw - 0.16, h: 0.7, fontSize: 12, color: i % 2 ? HEX.amber : "FFFFFF", fontFace: CODE_FONT, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: on("fshape") });
      });
      if (d.points) {
        card(s, MX, 4.0, W - 2 * MX, 2.8, HEX.tint);
        s.addText(bulletRuns(d.points, { fontSize: 14, color: HEX.ink }, { space: 6 }), { x: MX + 0.3, y: 4.15, w: W - 2 * MX - 0.6, h: 2.5, valign: "top", margin: 0, isTextBox: true, objectName: on("fp") });
      }
      if (d.notes) s.addNotes(d.notes);
    },
    summary(d) {
      const s = content(d.title || "이 장의 정리", { text: "요약", kind: "concept" });
      const n = d.items.length, rows = Math.ceil(n / 2), gap = 0.25;
      const cw = (W - 2 * MX - gap) / 2, ch = Math.min(1.25, (5.4 - gap * (rows - 1)) / rows);
      d.items.forEach((t, i) => {
        const x = MX + (i % 2) * (cw + gap), y = 1.35 + Math.floor(i / 2) * (ch + gap);
        card(s, x, y, cw, ch, HEX.tint);
        badge(s, x + 0.2, y + ch / 2 - 0.25, 0.5, "✓", HEX.teal, "FFFFFF");
        s.addText(rich(t, { fontSize: 14, color: HEX.ink }), { x: x + 0.9, y: y + 0.08, w: cw - 1.1, h: ch - 0.16, valign: "middle", margin: 0, isTextBox: true, objectName: on("sum") });
      });
      if (d.next) {
        const y = 1.35 + rows * (ch + gap);
        card(s, MX, y, W - 2 * MX, Math.max(0.6, 6.8 - y), HEX.ink);
        s.addText(rich("다음 장 예고  " + d.next, { fontSize: 14, color: "FFFFFF", codeColor: HEX.amber }), { x: MX + 0.3, y, w: W - 2 * MX - 0.6, h: Math.max(0.6, 6.8 - y), valign: "middle", margin: 0, isTextBox: true, objectName: on("next") });
      }
      if (d.notes) s.addNotes(d.notes);
    },
    homework(d) {
      R.cards({ title: d.title || "과제 (개인 심화 실습)", tag: { text: "과제", kind: "lab" }, cards: d.items, cols: d.items.length > 3 ? 2 : d.items.length, notes: d.notes, lead: d.lead });
    },
    credits() {
      R.bullets({
        title: "자료 출처와 라이선스", tag: { text: "출처", kind: "concept" },
        bullets: [
          "본 워크북은 『밑바닥부터 만들면서 배우는 LLM』(세바스찬 라시카 지음, 박해선 옮김, 길벗) 강의를 위한 **보조 교안**입니다. 설명과 실습 과제는 교안 작성자가 새로 구성했습니다.",
          "실습 저장소: [github.com/NohYounghoon3651/llm-from-scratch-workbook](https://github.com/NohYounghoon3651/llm-from-scratch-workbook) — 길벗 예제 코드, 장별 가이드, 워크시트, 슬라이드 코드 스크립트",
          "예제 코드 원본: `github.com/rasbt/LLMs-from-scratch` (원저자), `github.com/gilbutITbook/080421` (길벗), `github.com/rickiepark/llm-from-scratch` (옮긴이)",
          "해당 코드는 **Apache License 2.0**으로 배포됩니다. 재배포 시 라이선스 고지와 저작권 표시를 유지하세요.",
          "책 본문 내용과 그림은 저작권이 있으므로 학생들에게 **도서를 함께 참고**하도록 안내하세요. 본문 쪽수·절 번호는 번역서 기준입니다.",
          student ? "이 슬라이드는 **학생용**입니다(정답 노트 제외). 막히면 코드 패널 위 링크로 GitHub의 검증된 코드와 비교하세요." : "슬라이드 노트(발표자 노트)에 **강사용 정답과 해설**이 들어 있습니다. 학생 배포용은 `node build.js --student` 로 만드세요.",
          "'실행 결과 (예시)'는 저장소 노트북(Colab, PyTorch 2.6) 출력 기준입니다. 무작위 값이 들어가는 결과(생성 문장, 샘플링 개수, 손실 소수점)는 PyTorch 버전·장치에 따라 조금 다를 수 있습니다.",
        ],
      });
    },
  };

  // ---------------- 자기주도 학습 슬라이드 ----------------
  const L = (text, url) => `[${text}](${url})`;
  const goalsSlide = spec.slides.find((x) => x.type === "cards" && /목표|완성할 것/.test(x.title || ""));
  const labsAll = spec.slides.filter((x) => x.type === "lab");
  const fillsAll = spec.slides.filter((x) => x.type === "fill");
  const hours = (() => { const m = (spec.slides[0].meta || "").match(/소요:\s*([\d.]+)(?:~([\d.]+))?/); return m ? Number(m[2] || m[1]) : 2; })();

  // 링크 카드 격자
  function linkCards(title, tag, items, lead) {
    const s = content(title, tag);
    let top = 1.35;
    if (lead) { s.addText(rich(lead, { fontSize: 15, color: HEX.ink }), { x: MX, y: top, w: W - 2 * MX, h: 0.5, valign: "middle", margin: 0, isTextBox: true, objectName: on("lead") }); top += 0.6; }
    const cols = 2, rows = Math.ceil(items.length / cols), gap = 0.18;
    const cw = (W - 2 * MX - gap) / cols, ch = Math.min(1.25, (6.75 - top - gap * (rows - 1)) / rows);
    items.forEach((it, i) => {
      const x = MX + (i % cols) * (cw + gap), y = top + Math.floor(i / cols) * (ch + gap);
      card(s, x, y, cw, ch, i % 4 === 0 || i % 4 === 3 ? HEX.tint : HEX.tint2);
      badge(s, x + 0.15, y + 0.15, 0.42, it.icon || i + 1, it.hot ? HEX.amber : HEX.teal, it.hot ? HEX.ink : "FFFFFF");
      const fs = ch < 0.95 ? 11 : 12;
      s.addText([{ text: it.h, options: { fontSize: fs + 2, bold: true, color: HEX.ink, breakLine: true } },
        ...it.links.flatMap((lk, k) => [{ text: lk.text, options: { fontSize: fs, fontFace: CODE_FONT, color: HEX.tealDark, underline: { style: "sng" }, hyperlink: { url: lk.url, tooltip: lk.url } } },
          { text: k < it.links.length - 1 ? "  " : "", options: { fontSize: fs, ...(k === it.links.length - 1 ? { breakLine: true } : {}) } }]),
        ...rich(it.t, { fontSize: fs, color: HEX.gray })],
        { x: x + 0.7, y: y + 0.08, w: cw - 0.85, h: ch - 0.16, valign: "middle", margin: 0, isTextBox: true, fit: "shrink", objectName: on("lcard") });
    });
    return s;
  }

  const S = {
    howto() {
      R.steps({
        title: "혼자서 이 장을 완성하는 방법", tag: { text: "자기주도", kind: "lab" },
        lead: `이 슬라이드만 따라가면 됩니다. 밑줄 친 파일명은 **GitHub의 해당 파일·줄로 바로 연결**됩니다 (슬라이드쇼에서 클릭).`,
        steps: [
          { h: "가이드 읽기", t: [L("GUIDE.md", GH.guideUrl) + " 열기", "학습 목표·진행 순서 확인", "예상 시간 " + hours + "시간"] },
          { h: "실습 폴더 준비", t: ["`git pull` 로 저장소 최신화", "**실습 준비** 슬라이드대로 `my-labs/" + GH.key + "` 생성"] },
          { h: "코드 직접 입력", t: ["슬라이드 코드를 **직접 타이핑**해 실행", "막히면 코드 패널 위 링크로 검증된 코드와 비교"] },
          { h: "실습·워크시트", t: ["개인 실습·빈칸·퀴즈를 " + L("워크시트", GH.worksheetUrl) + "에 기록", "결과 캡처를 `my-labs` 에 저장"] },
          { h: "점검·기록", t: [L("학습 이슈 #" + GH.issue, GH.issueUrl) + " 체크리스트 확인", "자기 평가 루브릭으로 마무리"] },
        ],
        foot: GH.hasScript ? `이 장의 슬라이드 코드 전체: \`${GH.script}\` — 슬라이드 순서와 같으며 \`# %%\` 표시로 슬라이드 제목이 붙어 있습니다.` : `이 장은 개념 중심입니다. 실습 결과는 워크시트에 기록하세요.`,
      });
      linkBar(created[created.length - 1], [{ label: "가이드", text: GH.guide, url: GH.guideUrl }, { label: "위키", text: "장별 페이지", url: GH.wiki }]);
    },
    map() {
      const items = [
        { h: "학습 가이드", links: [{ text: GH.guide, url: GH.guideUrl }], t: "목표·진행 순서·실행 방법·문제 해결이 한 쪽에", hot: true, icon: "G" },
      ];
      if (GH.hasScript) items.push({ h: "슬라이드 코드 전체 (검증됨)", links: [{ text: GH.script, url: GH.scriptUrl(-1) }], t: "슬라이드 순서대로 실행 가능한 파이썬 스크립트", hot: true, icon: "S" });
      items.push({ h: "워크시트 (실습 기록지)", links: [{ text: GH.worksheet, url: GH.worksheetUrl }], t: `개인 실습 ${labsAll.length}개 · 빈칸 ${fillsAll.length}개 · 퀴즈 · 과제`, icon: "W" });
      if (GH.notebooks.length) items.push({ h: "본문 노트북 (길벗 예제)", links: GH.notebooks.map((f) => ({ text: f, url: GH.fileUrl(`${GH.mainDir}/${f}`) })), t: `\`${GH.mainDir}/\` — 슬라이드와 같은 흐름의 원본`, icon: "N" });
      if (GH.modules.length) items.push({ h: "보조 모듈·스크립트", links: GH.modules.slice(0, 4).map((f) => ({ text: f, url: GH.fileUrl(`${GH.mainDir}/${f}`) })), t: GH.modules.length > 4 ? `외 ${GH.modules.length - 4}개 — 이전 장 코드 모음, 가중치 다운로드 등` : "이전 장 코드 모음, 가중치 다운로드, 단독 실행 스크립트", icon: "M" });
      if (GH.data.length) items.push({ h: "실습 데이터", links: GH.data.slice(0, 3).map((f) => ({ text: f, url: GH.fileUrl(`${GH.mainDir}/${f}`) })), t: "작업 폴더로 복사해서 사용", icon: "D" });
      if (GH.solutions.length) items.push({ h: "연습문제 해답 (스스로 푼 뒤에)", links: GH.solutions.map((f) => ({ text: f, url: GH.fileUrl(`${GH.mainDir}/${f}`) })), t: "교재 연습문제의 공식 해답", icon: "A" });
      if (GH.bonus.length) items.push({ h: "보너스 자료 (심화)", links: GH.bonus.slice(0, 3).map((f) => ({ text: f, url: GH.treeUrl(`${GH.dir}/${f}`) })), t: GH.bonus.length > 3 ? `외 ${GH.bonus.length - 3}개 — 장 폴더에서 확인` : "책에 없는 추가 실험", icon: "B" });
      if (GH.key === "ch00") items.push({ h: "환경 설정 자료", links: [{ text: "Chapter00/setup", url: GH.treeUrl("Chapter00/setup") }, { text: "requirements.txt", url: GH.fileUrl("requirements.txt") }], t: "환경 점검 스크립트와 패키지 목록", icon: "E" });
      items.push({ h: "학습 이슈 · 위키", links: [{ text: "이슈 #" + GH.issue, url: GH.issueUrl }, { text: "위키 장 페이지", url: GH.wiki }], t: "진도 체크리스트와 온라인 가이드", icon: "I" });
      if (items.length % 2) items.push({ h: "질문하기", links: [{ text: "Discussions", url: GH.discussions }, { text: "실습 오류 신고", url: GH.newIssue }], t: "막힌 내용을 남기면 함께 해결합니다", icon: "?" });
      linkCards("이 장의 GitHub 자료 지도", { text: "GitHub", kind: "code" }, items.slice(0, 10), `장 폴더: [${GH.dir}/](${GH.folderUrl})  — 모든 파일은 아래 밑줄 링크로 바로 열 수 있습니다.`);
    },
    plan() {
      // 파트별 시간·실습 계획
      const parts = []; let cur = null;
      spec.slides.forEach((x) => {
        if (x.type === "section") { cur = { name: `${x.num}. ${x.title}`, n: 0, labs: [] }; parts.push(cur); }
        else if (cur) { cur.n++; if (x.type === "lab" || x.type === "fill") cur.labs.push(x.id); }
      });
      if (!parts.length) return;
      const tot = parts.reduce((a, p) => a + p.n, 0);
      const rows = parts.map((p) => {
        const min = Math.max(10, Math.round((hours * 60 * p.n) / tot / 10) * 10);
        return [p.name.replace(/\n/g, " "), `${min}분`, p.labs.length ? p.labs.join(", ") : "—", "☐ 1차   ☐ 복습"];
      });
      R.table({ title: "학습 계획과 진도 체크", tag: { text: "계획", kind: "lab" },
        lead: `총 **${hours}시간** 기준입니다. 한 번에 다 하지 말고 파트 단위로 끊어서 진행하고, 끝난 파트는 체크하세요.`,
        head: ["파트", "예상 시간", "실습·빈칸", "진도"], colW: [6.0, 1.5, 2.4, W - 2 * MX - 9.9], rows, size: rows.length > 8 ? 12 : 14,
        note: "권장 리듬: 개념 슬라이드 읽기 → 코드 직접 입력·실행 → 출력 비교 → 실습. 하루 학습이 끝나면 `my-labs` 를 커밋하세요." });
      linkBar(created[created.length - 1], [{ label: "진도표", text: "학습 이슈 #" + GH.issue, url: GH.issueUrl }, { label: "기록", text: GH.worksheet, url: GH.worksheetUrl }]);
    },
    checkpoint(secIdx, endIdx) {
      const sec = spec.slides[secIdx];
      const items = [], labs = [], checks = [];
      let big = null;
      for (let j = secIdx + 1; j < endIdx; j++) {
        const x = spec.slides[j];
        if ((x.type === "code" || x.type === "codeout") && (x.lang || "py") !== "bash" && GH.lines(j)) {
          const it = { t: x.title, r: GH.lines(j), u: GH.scriptUrl(j) };
          items.push(it);
          if (!big || it.r[1] - it.r[0] > big.r[1] - big.r[0]) big = it;
        }
        if (x.type === "codeout" && x.check) checks.push(x.check);
        if (x.type === "lab") labs.push({ t: `실습 ${x.id}  ${x.title}`, u: GH.ws(`실습 ${x.id}. ${x.title}`) });
        if (x.type === "fill") labs.push({ t: `빈칸 ${x.id}  ${x.title}`, u: GH.ws(`빈칸 ${x.id}. ${x.title}`) });
      }
      if (!items.length && !labs.length) return;
      const s = content(`파트 ${sec.num} 체크포인트: ${sec.title.replace(/\n/g, " ")}`, { text: "체크포인트", kind: "lab" });
      const lw = 7.7, px = MX + lw + 0.35, pw = W - MX - px;
      // 왼쪽 위: 실행한 코드 목록
      s.addText("✔ 실행한 코드  (줄 번호를 클릭하면 GitHub의 검증된 코드로 이동)", { x: MX, y: 1.3, w: lw, h: 0.4, fontSize: 14, bold: true, color: HEX.tealDark, margin: 0, isTextBox: true, objectName: on("cph") });
      const two = items.length > 8;
      const fs = items.length > 16 ? 10 : items.length > 8 ? 11 : 12;
      const per = two ? Math.ceil(items.length / 2) : items.length;
      const listH = Math.min(3.0, Math.max(0.5, per * fs * 1.75 / 72 + 0.1));
      [items.slice(0, per), items.slice(per)].forEach((grp, gi) => {
        if (!grp.length) return;
        const runs = [];
        grp.forEach((it, k) => {
          runs.push({ text: "☐ " + it.t.replace(/`/g, "") + "  ", options: { fontSize: fs, color: HEX.ink } });
          runs.push({ text: `L${it.r[0]}–${it.r[1]}`, options: { fontSize: fs - 1, fontFace: CODE_FONT, color: HEX.tealDark, underline: { style: "sng" }, hyperlink: { url: it.u, tooltip: it.u }, ...(k < grp.length - 1 ? { breakLine: true } : {}) } });
        });
        const cw = two ? (lw - 0.2) / 2 : lw;
        s.addText(runs, { x: MX + gi * (cw + 0.2), y: 1.75, w: cw, h: listH, valign: "top", margin: 0, isTextBox: true, paraSpaceAfter: 3, objectName: on("cpl") });
      });
      // 왼쪽 아래: 스스로 확인 질문
      const qy = 1.75 + listH + 0.2;
      const qs = checks.slice(0, 4);
      card(s, MX, qy, lw, 6.7 - qy, HEX.tint);
      s.addText("🤔 스스로 확인하기", { x: MX + 0.25, y: qy + 0.12, w: lw - 0.5, h: 0.35, fontSize: 14, bold: true, color: HEX.ink, margin: 0, isTextBox: true, objectName: on("cpq") });
      const qitems = [...qs, ...["이 파트의 코드에서 **입력과 출력의 모양(shape)**이 어떻게 바뀌는지 한 줄씩 설명할 수 있나요?", "값(시드, 길이, 차원)을 하나 바꾸면 출력이 어떻게 달라질지 **먼저 예측한 뒤** 실행해 보세요.", `이 파트의 핵심(${(sec.desc || sec.title).replace(/\n/g, " ").slice(0, 60)})을 **세 문장으로 설명**해 워크시트 메모란에 적어 보세요.`]].slice(0, 5);
      const ql = est(qitems, 70), qh = 6.7 - qy - 0.6;
      s.addText(bulletRuns(qitems, { fontSize: ql * 0.24 > qh ? 10 : ql * 0.26 > qh ? 11 : 12, color: HEX.ink }, { space: 4 }), { x: MX + 0.25, y: qy + 0.5, w: lw - 0.5, h: 6.7 - qy - 0.6, valign: "top", margin: 0, isTextBox: true, objectName: on("cpqs") });
      // 오른쪽: 실습 + 다시 쓰기 도전
      card(s, px, 1.3, pw, 5.4, "FFF4E0");
      const runs = [{ text: labs.length ? "📝 이 파트의 실습" : "📝 기록", options: { fontSize: 14, bold: true, color: HEX.coral, breakLine: true } }];
      if (labs.length) labs.forEach((l) => runs.push({ text: "☐ " + l.t.replace(/`/g, ""), options: { fontSize: 12, color: HEX.tealDark, underline: { style: "sng" }, hyperlink: { url: l.u, tooltip: "워크시트에 기록" }, breakLine: true } }));
      else runs.push({ text: "코드 실행 결과를 워크시트 메모란에 적어 두세요", options: { fontSize: 12, color: HEX.ink, breakLine: true } });
      runs.push({ text: " ", options: { fontSize: 8, breakLine: true } });
      if (big) {
        runs.push({ text: "💪 다시 쓰기 도전", options: { fontSize: 14, bold: true, color: HEX.coral, breakLine: true } });
        runs.push(...rich(`슬라이드를 덮고 **${big.t.replace(/`/g, "")}** 코드를 처음부터 다시 작성해 실행하세요. 다 쓴 뒤 `, { fontSize: 12, color: HEX.ink }));
        runs.push({ text: `L${big.r[0]}–${big.r[1]}`, options: { fontSize: 11, fontFace: CODE_FONT, color: HEX.tealDark, underline: { style: "sng" }, hyperlink: { url: big.u, tooltip: big.u } } });
        runs.push({ text: " 와 비교합니다.", options: { fontSize: 12, color: HEX.ink, breakLine: true } });
        runs.push({ text: " ", options: { fontSize: 8, breakLine: true } });
      }
      runs.push(...rich("모두 체크했다면 다음 파트로 넘어갑니다. 막힌 곳은 **막혔을 때** 슬라이드를 보세요.", { fontSize: 12, color: HEX.ink }));
      s.addText(runs, { x: px + 0.25, y: 1.45, w: pw - 0.5, h: 5.1, valign: "top", margin: 0, isTextBox: true, paraSpaceAfter: 5, objectName: on("cpr") });
      linkBar(s, [{ label: "장 전체 코드", text: GH.script, url: GH.scriptUrl(-1) }, { label: "기록", text: "워크시트", url: GH.worksheetUrl }]);
    },
    stuck() {
      R.steps({
        title: "막혔을 때 이렇게 해결하세요", tag: { text: "도움", kind: "warn" },
        steps: [
          { h: "오류 메시지 읽기", t: ["마지막 줄의 **오류 이름**과 메시지 확인", "어느 줄에서 났는지 확인"] },
          { h: "문제 해결 표", t: ["이 장의 트러블슈팅 슬라이드", L("위키: 자주 발생하는 문제", GH.trouble)] },
          { h: "검증된 코드와 비교", t: GH.hasScript ? ["코드 패널 위 링크 → " + L(GH.key + "_slides.py", GH.scriptUrl(-1)), "오타·들여쓰기·실행 순서 확인"] : ["슬라이드 코드와 한 줄씩 비교", "실행 순서 확인"] },
          { h: "원본으로 확인", t: GH.notebooks.length ? ["원본 노트북 " + L(GH.notebooks[0], GH.fileUrl(`${GH.mainDir}/${GH.notebooks[0]}`)) + " 실행", "같은 오류면 환경 문제"] : ["0장 환경 점검 다시 실행", "가상환경 활성화 확인"] },
          { h: "질문하기", t: [L("Discussions", GH.discussions) + " 에 질문", "코드 오류는 " + L("실습 오류 이슈", GH.newIssue) + " (환경·오류 전문 첨부)"] },
        ],
        foot: "질문할 때는 ① 슬라이드 번호 ② 실행 환경(WSL/Colab) ③ 오류 메시지 전체 ④ 시도한 방법을 함께 적으면 빨리 해결됩니다.",
      });
    },
    rubric() {
      if (!goalsSlide) return;
      const rows = goalsSlide.cards.map((c) => [c.h, (Array.isArray(c.t) ? c.t.join(" / ") : c.t), "☐", "☐", "☐"]);
      R.table({ title: "자기 평가 루브릭", tag: { text: "자기 평가", kind: "lab" },
        lead: "각 목표마다 도달한 단계에 체크하세요. **3단계가 아닌 항목**은 해당 파트 슬라이드와 실습을 다시 진행합니다.",
        head: ["학습 목표", "할 수 있나요?", "1 따라 실행", "2 혼자 구현", "3 설명·변형"], colW: [2.6, W - 2 * MX - 2.6 - 4.2, 1.4, 1.4, 1.4], rows, size: rows.length > 5 ? 12 : 13,
        note: "1 = 슬라이드 코드를 따라 실행하고 결과를 확인함 · 2 = 슬라이드를 보지 않고 다시 작성함 · 3 = 다른 사람에게 설명하거나 값을 바꿔 실험함" });
      linkBar(created[created.length - 1], [{ label: "기록", text: GH.worksheet, url: GH.worksheetUrl }, { label: "체크", text: "학습 이슈 #" + GH.issue, url: GH.issueUrl }]);
    },
    finish() {
      const items = [
        { h: "결과 저장", links: [], t: "`my-labs/" + GH.key + "` 의 노트북·캡처·워크시트를 커밋 (`git add . && git commit -m \"" + GH.key + " 완료\"`)", icon: "1" },
        { h: "진도 체크", links: [{ text: "학습 이슈 #" + GH.issue, url: GH.issueUrl }], t: "체크리스트의 모든 항목을 확인했는지 점검", icon: "2" },
        { h: "자기 점검", links: [{ text: GH.worksheet, url: GH.worksheetUrl }], t: "퀴즈를 슬라이드 없이 다시 풀어 보기", icon: "3" },
      ];
      if (GH.bonus.length) items.push({ h: "더 해 보기 (선택)", links: GH.bonus.slice(0, 2).map((f) => ({ text: f, url: GH.treeUrl(`${GH.dir}/${f}`) })), t: "보너스 자료로 심화 실험", icon: "+" });
      else items.push({ h: "복습", links: [{ text: "위키 장 페이지", url: GH.wiki }], t: "요약과 문제 해결 표 다시 읽기", icon: "+" });
      if (GH.next) items.push({ h: "다음 장 준비", links: [{ text: GH.next.dir + "/GUIDE.md", url: GH.next.guideUrl }, { text: "이슈 #" + ISSUE_OF(GH.next.key), url: GH.next.issueUrl }], t: "다음 장 가이드의 학습 목표를 미리 읽기", icon: "→", hot: true });
      else items.push({ h: "과정 완료", links: [{ text: "README", url: require("./github").REPO }], t: "학기 프로젝트: 배운 기법을 조합해 나만의 모델 만들기", icon: "★", hot: true });
      items.push({ h: "피드백", links: [{ text: "Discussions", url: GH.discussions }], t: "슬라이드에서 헷갈린 부분을 남겨 주세요", icon: "✉" });
      linkCards("마무리: 제출과 다음 단계", { text: "마무리", kind: "lab" }, items, "이 장을 끝냈다면 아래 순서로 마무리합니다.");
    },
  };
  const ISSUE_OF = (k) => require("./github").ORDER.indexOf(k) + 1;

  // 슬라이드 명세 + 자기주도 슬라이드 + GitHub 링크
  const goalsIdx = goalsSlide ? spec.slides.indexOf(goalsSlide) : 0;
  const sumIdx = spec.slides.findIndex((x) => x.type === "summary");
  const scriptLink = (i) => { const r = GH.lines(i); return r ? { text: `${GH.script}#L${r[0]}-L${r[1]}`, url: GH.scriptUrl(i) } : null; };
  const secRange = (i) => {
    let a = Infinity, b = 0;
    for (let j = i + 1; j < spec.slides.length && spec.slides[j].type !== "section"; j++) { const r = GH.lines(j); if (r) { a = Math.min(a, r[0]); b = Math.max(b, r[1]); } }
    return b ? [a, b] : null;
  };
  const plain = (t) => String(t || "").replace(/\*\*|`/g, "").replace(/\[([^\]]+)\]\([^)]+\)/g, "$1").replace(/^- /, "");
  function autoNotes(d) {
    const L = [];
    const lst = (xs) => (xs || []).map((x, k) => `${k + 1}) ${plain(typeof x === "string" ? x : x.h + " — " + [].concat(x.t || []).map(plain).join(" "))}`).join("\n");
    if (d.type === "section") return `[강의 대본] 이번 파트는 "${plain(d.title)}"입니다. ${plain(d.desc)}\n시작 질문: 지난 파트에서 만든 결과물이 이번 파트에서 어떻게 쓰일지 학생에게 먼저 물어봅니다.`;
    if (d.lead) L.push(plain(d.lead));
    if (d.desc) L.push(plain(d.desc));
    if (d.bullets) L.push("핵심 내용:\n" + lst(d.bullets));
    if (d.cards) L.push("카드 순서대로 설명:\n" + lst(d.cards));
    if (d.steps) L.push("단계 순서대로 설명:\n" + lst(d.steps));
    if (d.items) L.push("정리 항목:\n" + lst(d.items));
    if (d.rows && d.head) L.push(`표 읽는 법: 열은 ${d.head.join(" / ")} 입니다. 행마다 차이를 짚어 줍니다.`);
    if (d.code) L.push("진행: 학생이 코드를 직접 입력하게 한 뒤 실행합니다. 강사는 한 줄씩 읽으며 입력·출력 텐서의 모양을 말로 확인합니다.");
    if (d.points) L.push("코드 읽기 포인트:\n" + lst(d.points));
    if (d.check) L.push("실행 후 확인: " + plain(d.check));
    if (d.side) L.push("옆 상자: " + plain(d.side.title) + " — " + [].concat(d.side.text || []).map(plain).join(" "));
    if (d.flow) L.push("텐서 모양 흐름: " + d.flow.map((f) => plain(f.op) + " " + plain(f.shape)).join(" → "));
    return "[강의 대본] " + plain(d.title) + "\n" + L.join("\n");
  }
  let openSec = -1;
  spec.slides.forEach((sl, i) => {
    if ((sl.type === "section" || i === sumIdx) && openSec >= 0) { S.checkpoint(openSec, i); openSec = -1; }
    if (sl.type === "section") openSec = i;
    if (i === sumIdx) { S.stuck(); S.rubric(); }
    const fn = R[sl.type];
    if (!fn) throw new Error("unknown type " + sl.type);
    if (!sl.notes && !student) sl = { ...sl, notes: autoNotes(sl) };
    created = [];
    const isPy = (sl.lang || "py") !== "bash";
    labelLink = null;
    if ((sl.type === "code" || sl.type === "codeout") && isPy && GH.lines(i)) {
      const r = GH.lines(i);
      labelLink = { text: `${GH.script}  L${r[0]}–L${r[1]}`, url: GH.scriptUrl(i) };
    }
    fn(sl);
    labelLink = null;
    const nb = GH.notebooks[0] ? { label: "원본", text: GH.notebooks[0], url: GH.fileUrl(`${GH.mainDir}/${GH.notebooks[0]}`) } : null;
    let bar = null;
    if (sl.type === "code" || sl.type === "codeout") {
      bar = isPy ? [scriptLink(i) && { label: "이 코드", ...scriptLink(i) }, nb, { label: "기록", text: "워크시트", url: GH.worksheetUrl }]
                 : [{ label: "가이드", text: GH.guide, url: GH.guideAnchor("실행 방법") }, { label: "폴더", text: GH.dir + "/", url: GH.folderUrl }];
    } else if (sl.type === "lab") {
      bar = [{ label: "기록", text: `워크시트 · 실습 ${sl.id}`, url: GH.ws(`실습 ${sl.id}. ${sl.title}`) }, { label: "체크", text: "학습 이슈 #" + GH.issue, url: GH.issueUrl }, nb];
    } else if (sl.type === "fill") {
      bar = [{ label: "기록", text: `워크시트 · 빈칸 ${sl.id}`, url: GH.ws(`빈칸 ${sl.id}. ${sl.title}`) }, scriptLink(i) && { label: "위치", ...scriptLink(i) }];
    } else if (sl.type === "quiz") {
      bar = [{ label: "기록", text: "워크시트 · 확인 퀴즈", url: GH.ws("확인 퀴즈") }];
    } else if (sl.type === "trouble") {
      bar = [{ label: "더 보기", text: "위키 · 자주 발생하는 문제", url: GH.trouble }, { label: "신고", text: "실습 오류 이슈", url: GH.newIssue }];
    } else if (sl.type === "homework") {
      bar = [{ label: "기록", text: "워크시트 · 과제", url: GH.ws("과제") }, GH.bonus[0] && { label: "보너스", text: GH.bonus[0], url: GH.treeUrl(`${GH.dir}/${GH.bonus[0]}`) }];
    }
    if (bar) created.forEach((s) => linkBar(s, bar));
    if (sl.type === "section") {
      const r = secRange(i);
      const sl2 = pres._slides ? pres._slides[pres._slides.length - 1] : null;
      if (sl2) linkBar(sl2, [r && { label: "이 파트 코드", text: `${GH.script}#L${r[0]}-L${r[1]}`, url: require("./github").blob(GH.script) + `#L${r[0]}-L${r[1]}` }, { label: "가이드", text: GH.guide, url: GH.guideUrl }], true);
    }
    if (i === goalsIdx) { S.howto(); S.map(); S.plan(); }
    if (i === sumIdx) S.finish();
  });
  return pres.writeFile({ fileName: outFile }).then(() => outFile);
}
module.exports = { buildDeck };
