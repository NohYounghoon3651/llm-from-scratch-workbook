// 사용법: node build.js [ch00 ch01 ... appE]   (인자가 없으면 전체)
// 결과: tools/slides/build/<덱>.pptx  (발표자 노트에 강사용 정답 포함)
const { buildDeck } = require("./engine");
const all = ["ch00", "ch01", "ch02", "ch03", "ch04", "ch05", "ch06", "ch07", "appA", "appD", "appE"];
const names = process.argv.slice(2).length ? process.argv.slice(2) : all;
(async () => {
  for (const n of names) {
    const spec = require(`./decks/${n}.js`);
    const f = await buildDeck(spec, `${__dirname}/build/${n}.pptx`);
    console.log("built", f);
  }
})().catch((e) => { console.error(e); process.exit(1); });
