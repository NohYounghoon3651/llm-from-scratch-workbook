// pptxgenjs 3.x 를 복사해 두 군데를 고친 build/pptxgen-patched.js 를 만듭니다.
// 1) 글머리표 문단 안의 두 번째 이후 텍스트 런(_cont)이 새 문단을 시작하지 않도록
// 2) 한 문단에 <a:pPr> 가 여러 번 들어가지 않도록 첫 런에서만 출력
const fs = require("fs");
const path = require("path");
const src = path.join(path.dirname(require.resolve("pptxgenjs")), "pptxgen.cjs.js");
let s = fs.readFileSync(src, "utf8");
const a = "else if (arrTexts.length > 0 && textObj.options.bullet && arrTexts.length > 0) {";
const b = "strSlideXml += paragraphPropXml.replace('<a:pPr></a:pPr>', ''); // IMPORTANT";
if (!s.includes(a) || !s.includes(b)) throw new Error("pptxgenjs 버전이 달라 패치 위치를 찾지 못했습니다 (4.0.x 사용)");
s = s.replace(a, "else if (arrTexts.length > 0 && textObj.options.bullet && !textObj.options._cont && arrTexts.length > 0) {");
s = s.replace(b, "if (idx === 0) strSlideXml += paragraphPropXml.replace('<a:pPr></a:pPr>', ''); // IMPORTANT");
s = `module.paths.unshift(${JSON.stringify(path.dirname(path.dirname(src)))}, ${JSON.stringify(path.dirname(path.dirname(path.dirname(src))))});\n` + s;
fs.mkdirSync(path.join(__dirname, "build"), { recursive: true });
fs.writeFileSync(path.join(__dirname, "build", "pptxgen-patched.js"), s);
console.log("patched:", src);
