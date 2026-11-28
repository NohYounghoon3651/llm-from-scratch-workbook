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
  // **굵게** 와 `코드` 지원
  const parts = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let i = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > i) parts.push({ text: text.slice(i, m.index), options: { ...base } });
    const t = m[0];
    if (t.startsWith("**")) parts.push({ text: t.slice(2, -2), options: { ...base, bold: true } });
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

function buildDeck(spec, outFile) {
  const pres = new pptxgen();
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

  function content(title, tag) {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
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
      s.addText(label, { x: x + 0.85, y: y + 0.06, w: w - 1.0, h: 0.26, fontSize: 10, color: "8A93A8", fontFace: CODE_FONT, margin: 0, isTextBox: true, objectName: on("codelabel") });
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
      s.addNotes("[강사용 해설]\n" + (d.answer || "학생별 결과를 확인하세요."));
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
      s.addNotes("[정답]\n" + d.answer);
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
      s.addNotes("[퀴즈 정답]\n" + d.qs.map((q, i) => `Q${i + 1}. ${q.a}`).join("\n"));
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
          "슬라이드의 예제 코드는 공식 저장소 코드를 바탕으로 합니다: `github.com/rasbt/LLMs-from-scratch` (원저자), `github.com/gilbutITbook/080421` (길벗), `github.com/rickiepark/llm-from-scratch` (옮긴이)",
          "해당 코드는 **Apache License 2.0**으로 배포됩니다. 재배포 시 라이선스 고지와 저작권 표시를 유지하세요.",
          "책 본문 내용과 그림은 저작권이 있으므로 학생들에게 **도서를 함께 참고**하도록 안내하세요. 본문 쪽수·절 번호는 번역서 기준입니다.",
          "슬라이드 노트(발표자 노트)에 **강사용 정답과 해설**이 들어 있습니다. 학생 배포용은 노트를 지우고 PDF로 내보내세요.",
          "'실행 결과 (예시)'는 저장소 노트북(Colab, PyTorch 2.6) 출력 기준입니다. 무작위 값이 들어가는 결과(생성 문장, 샘플링 개수, 손실 소수점)는 PyTorch 버전·장치에 따라 조금 다를 수 있습니다.",
        ],
      });
    },
  };

  spec.slides.forEach((sl) => {
    const fn = R[sl.type];
    if (!fn) throw new Error("unknown type " + sl.type);
    fn(sl);
  });
  return pres.writeFile({ fileName: outFile }).then(() => outFile);
}
module.exports = { buildDeck };
