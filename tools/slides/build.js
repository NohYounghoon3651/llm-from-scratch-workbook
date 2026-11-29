// 사용법: node build.js [--student] [ch00 ch01 ... appE]   (덱 이름이 없으면 전체)
// 결과: tools/slides/build/<덱>.pptx (강사용: 발표자 노트에 정답), --student 이면 <덱>-student.pptx (노트 없음)
const { buildDeck } = require("./engine");
const all = ["ch00", "ch01", "ch02", "ch03", "ch04", "ch05", "ch06", "ch07", "appA", "appD", "appE"];
const args = process.argv.slice(2);
const student = args.includes("--student");
const names = args.filter((a) => !a.startsWith("--"));
(async () => {
  for (const n of names.length ? names : all) {
    const spec = require("./load").loadDeck(n);
    const f = await buildDeck(spec, `${__dirname}/build/${n}${student ? "-student" : ""}.pptx`, { key: n, variant: student ? "student" : "instructor" });
    console.log("built", f);
  }
})().catch((e) => { console.error(e); process.exit(1); });
