// 슬라이드 덱(tools/slides/decks)에서 코드 조각을 순서대로 뽑아 build/snippets.json 에 저장
const fs = require("fs");
const path = require("path");
const decks = ["ch00", "ch01", "ch02", "ch03", "ch04", "ch05", "ch06", "ch07", "appA", "appD", "appE"];
const out = [];
for (const n of decks) {
  const spec = require(path.join(__dirname, "..", "slides", "load.js")).loadDeck(n);
  spec.slides.forEach((s, i) => {
    if (s.code && s.type !== "exercise") out.push({ deck: n, i, type: s.type, title: s.title || s.id, lang: s.lang || "py", code: s.code, answer: s.answer || null });
  });
}
fs.mkdirSync(path.join(__dirname, "build"), { recursive: true });
fs.writeFileSync(path.join(__dirname, "build", "snippets.json"), JSON.stringify(out, null, 1));
console.log(`${out.length} snippets (${out.filter((o) => o.lang !== "bash").length} python)`);
