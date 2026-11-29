// 확장 슬라이드의 손계산 예제용 작은 수치 도구 (슬라이드 숫자를 직접 계산해 오타를 막음)
const r = (x, d = 4) => Math.round(x * 10 ** d) / 10 ** d;
const softmax = (v) => { const m = Math.max(...v.filter((x) => x !== -Infinity)); const e = v.map((x) => (x === -Infinity ? 0 : Math.exp(x - m))); const s = e.reduce((a, b) => a + b, 0); return e.map((x) => x / s); };
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const matmul = (A, B) => A.map((row) => B[0].map((_, j) => row.reduce((s, x, k) => s + x * B[k][j], 0)));
const T = (A) => A[0].map((_, j) => A.map((row) => row[j]));
const scale = (A, c) => A.map((row) => row.map((x) => x * c));
const round2 = (A, d = 4) => A.map((row) => row.map((x) => (x === -Infinity ? "-inf" : r(x, d))));
const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;
const variance = (v) => { const m = mean(v); return mean(v.map((x) => (x - m) ** 2)); };
const gelu = (x) => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)));
const relu = (x) => Math.max(0, x);
const fmt = (v, d = 4) => "[" + v.map((x) => r(x, d).toFixed(d)).join(", ") + "]";
// 결정적 의사난수 (슬라이드 예제용)
function rng(seed) { let s = seed >>> 0; return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 2 ** 32; }; }
const inputs = [ // 3장 예제 문장 "Your journey starts with one step" 의 3차원 임베딩 (예제 코드와 동일)
  [0.43, 0.15, 0.89], [0.55, 0.87, 0.66], [0.57, 0.85, 0.64], [0.22, 0.58, 0.33], [0.77, 0.25, 0.10], [0.05, 0.80, 0.55]];
const words = ["Your", "journey", "starts", "with", "one", "step"];
module.exports = { r, softmax, dot, matmul, T, scale, round2, mean, variance, gelu, relu, fmt, rng, inputs, words };
