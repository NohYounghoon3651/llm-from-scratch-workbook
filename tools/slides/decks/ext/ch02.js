// 2장 확장: 텍스트 데이터 — 개념 해설, 손계산, 단계 그림, 연습문제 (강의용으로 새로 작성)
const M = require("./_math");
const fs = require("fs");
const path = require("path");
const RAW = fs.readFileSync(path.join(__dirname, "..", "..", "..", "..", "Chapter02", "01_main-chapter-code", "the-verdict.txt"), "utf-8");
const TOK = RAW.split(/([,.:;?_!"()']|--|\s)/).map((t) => t.trim()).filter(Boolean);
const VOC = [...new Set(TOK)].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));

// 작은 BPE 학습 시뮬레이션 (장난감 말뭉치)
const corpus = { "low": 5, "lower": 2, "newest": 6, "widest": 3 };
function bpe(steps) {
  let vocab = Object.fromEntries(Object.entries(corpus).map(([w, c]) => [w.split("").concat("_").join(" "), c]));
  const log = [];
  for (let s = 0; s < steps; s++) {
    const pairs = {};
    for (const [w, c] of Object.entries(vocab)) { const t = w.split(" "); for (let i = 0; i < t.length - 1; i++) { const p = t[i] + " " + t[i + 1]; pairs[p] = (pairs[p] || 0) + c; } }
    const best = Object.entries(pairs).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))[0];
    const [a, b] = best[0].split(" ");
    const nv = {};
    for (const [w, c] of Object.entries(vocab)) { const t = w.split(" "); const o = []; for (let i = 0; i < t.length; i++) { if (i < t.length - 1 && t[i] === a && t[i + 1] === b) { o.push(a + b); i++; } else o.push(t[i]); } nv[o.join(" ")] = c; }
    vocab = nv;
    log.push({ pair: `${a} + ${b} → ${a + b}`, count: best[1], words: Object.keys(vocab) });
  }
  return log;
}
const B = bpe(6);
// 슬라이딩 윈도
const ids = [40, 367, 2885, 1464, 1807, 3619, 402, 271, 10899, 2138, 257, 7026];
const win = (L, st) => { const out = []; for (let i = 0; i + L < ids.length; i += st) out.push([ids.slice(i, i + L), ids.slice(i + 1, i + L + 1)]); return out; };
// 임베딩 조회 예
const g = M.rng(11);
const E = Array.from({ length: 6 }, () => Array.from({ length: 3 }, () => M.r(g() * 2 - 1, 2)));
const P = Array.from({ length: 4 }, () => Array.from({ length: 3 }, () => M.r(g() * 2 - 1, 2)));

module.exports = {
  start: [
    { type: "flow", title: "2장 전체 파이프라인", lead: "원시 텍스트가 모델 입력이 되기까지 다섯 단계를 거칩니다.", nodes: [{ t: "원시 텍스트", sub: "str" }, { t: "토큰화", sub: "list[str]" }, { t: "토큰 ID", sub: "list[int]" }, { t: "입력-타깃 쌍", sub: "[B, L] ×2" }, { t: "임베딩", sub: "[B, L, d]" }],
      frames: [0, 1, 2, 3, 4].map((i) => ({ hl: i, text: [["사람이 읽는 문자열. 소설 한 편(약 2만 자)으로 시작", "문자열을 단어·부분 단어 단위로 자름 (2.2, 2.5)", "어휘 사전으로 각 토큰을 정수로 바꿈 (2.3~2.5)", "다음 토큰 예측용 (입력, 정답) 묶음 생성 (2.6)", "정수를 학습 가능한 벡터로 바꾸고 위치 정보 추가 (2.7~2.8)"][i]], say: `[강의 대본] ${i + 1}단계를 설명하고, 해당 절 번호를 칠판에 적어 둡니다.` })) },
    { type: "table", title: "이 장의 핵심 객체와 모양", head: ["이름", "타입·모양", "만드는 곳", "쓰는 곳"], colW: [2.6, 3.2, 3.2, 3.3],
      rows: [["`raw_text`", "str (20,479자)", "2.2 파일 읽기", "토큰화 전체"], ["`vocab`", "dict[str, int]", "2.3", "SimpleTokenizer"], ["`tokenizer`", "tiktoken (어휘 50,257)", "2.5", "3~7장 전부"], ["`dataloader`", "(입력, 타깃) [8, 4]", "2.6", "5장 훈련"], ["`token_embedding_layer`", "nn.Embedding(50257, 256)", "2.7", "4장 GPT"], ["`input_embeddings`", "[8, 4, 256]", "2.8", "3장 어텐션 입력"]] },
  ],
  "S:1": [
    { type: "cards", title: "왜 '임베딩'이 필요한가", cards: [
      { h: "신경망은 숫자만 계산", t: ["문자열을 직접 곱하거나 더할 수 없음", "연속적인 실수 벡터로 바꿔야 함"] },
      { h: "원-핫의 한계", t: ["어휘 5만 개면 5만 차원, 대부분 0", "모든 단어 사이 거리가 같음 → 의미 표현 불가"] },
      { h: "밀집 임베딩", t: ["수백 차원 실수 벡터", "비슷한 단어는 가까운 벡터", "훈련으로 함께 학습"] }],
      notes: "[강의 대본] 원-핫과 임베딩을 대비시킵니다. 원-핫에서 cat 과 dog 의 거리는 cat 과 car 의 거리와 같습니다. 임베딩에서는 의미가 거리로 표현됩니다." },
    { type: "grid", title: "원-핫 인코딩 예 (어휘 6개)", data: ["the", "cat", "sat", "on", "mat", "dog"].map((_, i) => Array.from({ length: 6 }, (_, j) => (i === j ? 1 : 0))), rowLabels: ["the", "cat", "sat", "on", "mat", "dog"], colLabels: ["0", "1", "2", "3", "4", "5"],
      frames: [{ hl: [[1, 1], [5, 5]], text: ["cat 과 dog 의 내적 = 0", "cat 과 mat 의 내적도 0", "→ 원-핫은 '비슷함'을 표현하지 못함", "실제 어휘 50,257개면 벡터 하나가 50,257차원"] }] },
    { type: "bullets", title: "Word2Vec 에서 LLM 임베딩까지", bullets: ["Word2Vec(2013): 주변 단어로 단어를 예측하며 임베딩을 학습 — 'king − man + woman ≈ queen'", "이런 임베딩은 **단어마다 하나로 고정**: 'bank'(은행/강둑)를 구분 못 함", "LLM은 임베딩 층을 **모델과 함께** 훈련 → 과제에 맞게 최적화", "그 위의 어텐션 층이 문맥에 따라 표현을 바꿈 (3장) → 다의어 해결", "GPT-2 small 768차원, GPT-3 12,288차원"], side: { title: "생각해 보기", text: ["임베딩 차원이 크면 무엇이 좋아지고 무엇이 나빠질까?", "→ 표현력 ↑, 파라미터·연산량 ↑"] } },
    { type: "bullets", title: "정규식 토큰화의 설계 선택", bullets: ["`re.split(r'([,.:;?_!\"()\\']|--|\\s)', text)`: 구두점과 공백에서 자르고 **구분자도 남김**", "공백 제거 여부: 메모리↓ vs 들여쓰기 의미(파이썬 코드) 손실", "대소문자 유지: 'Apple'(회사)과 'apple' 구분, 문장 시작 정보 보존", "약어·축약형(`don't`, `U.S.`) 처리는 단순 규칙으로 완벽하기 어려움", "→ 2.5절 BPE가 이 문제들을 데이터 기반으로 해결"] },
    { type: "exercise", id: "2-A", title: "토큰화 규칙 비교", q: ["문장 `\"Hello, world. Is this-- a test?\"` 를", "① `re.split(r'(\\s)', …)` ② `re.split(r'([,.]|\\s)', …)` ③ 슬라이드의 최종 정규식 으로 나눈 뒤 빈 문자열·공백을 제거하면 각각 몇 개의 토큰이 나오나요?"], hint: ["괄호로 감싼 그룹은 결과에 포함됨", "`--` 는 마지막 정규식에서만 따로 분리"],
      answer: "① ['Hello,', 'world.', 'Is', 'this--', 'a', 'test?'] → 6개 ② ['Hello', ',', 'world', '.', 'Is', 'this--', 'a', 'test?'] → 8개 ③ ['Hello', ',', 'world', '.', 'Is', 'this', '--', 'a', 'test', '?'] → 10개" },
  ],
  "S:2": [
    { type: "flow", title: "어휘 사전 만들기 4단계", nodes: [{ t: "전체 토큰 목록", sub: "4,690개" }, { t: "중복 제거 set()", sub: "고유 토큰" }, { t: "정렬 sorted()", sub: "알파벳 순" }, { t: "번호 매기기", sub: "{토큰: ID}" }],
      frames: [0, 1, 2, 3].map((i) => ({ hl: i, text: [["소설 전체를 토큰화한 결과", "같은 단어는 하나만 남김", "정렬하면 실행할 때마다 같은 ID가 보장됨", "enumerate 로 0부터 번호. 역사전 {ID: 토큰}도 함께"][i]] })) },
    { type: "grid", title: "인코드 → 디코드 왕복 확인", lead: "인코드 후 디코드하면 원문이 그대로 돌아와야 합니다 (공백 처리 주의).", data: [["\"It's", "the", "last", "he", "painted"], ["1", "56", "2", "850", "988"]].map((r) => r), rowLabels: ["토큰", "ID(예시)"],
      frames: [{ text: ["ID 값은 어휘 사전에 따라 달라짐 (예시)", "디코드 후 `re.sub(r'\\s+([,.?!\"()\\'])', r'\\1', text)` 로 구두점 앞 공백 제거", "왕복이 깨지는 곳 = 토크나이저 버그"] }] },
    { type: "table", title: "특수 토큰 정리", head: ["토큰", "의미", "쓰는 곳"], colW: [2.8, 4.6, 4.9],
      rows: [["`<|unk|>`", "어휘에 없는 단어", "SimpleTokenizerV2 (BPE에서는 불필요)"], ["`<|endoftext|>`", "문서 경계 / 패딩", "GPT-2 (ID 50256), 7장 패딩"], ["[BOS] / [EOS]", "시퀀스 시작 / 끝", "다른 모델들"], ["[PAD]", "길이 맞추기", "BERT 계열, 7장은 50256으로 대체"], ["[CLS] / [SEP]", "분류용 요약 / 문장 구분", "BERT (GPT는 마지막 토큰 사용, 6장)"]] },
    { type: "bullets", title: "<|endoftext|> 가 왜 필요한가", bullets: ["훈련 데이터는 서로 무관한 문서 여러 개를 이어 붙여 만듦", "경계 표시가 없으면 앞 문서 끝과 뒷 문서 시작이 이어진 문장처럼 학습됨", "`<|endoftext|>` 를 끼워 넣으면 모델이 '여기서 주제가 바뀐다'를 배움", "생성 시 이 토큰이 나오면 멈추는 신호로도 사용 (5장 `eos_id`)", "GPT-2는 패딩에도 같은 토큰을 씀 (7장)"] },
    { type: "exercise", id: "2-B", title: "OOV 처리", q: ["어휘 사전에 'Hello'와 'palace'가 없을 때 `SimpleTokenizerV2` 로 \"Hello, do you like tea?\" 를 인코드·디코드하면 어떤 문자열이 되나요?", "이 방식의 단점은?"], hint: ["모르는 토큰 → <|unk|>"],
      answer: "디코드 결과: \"<|unk|>, do you like tea?\". 원래 단어 정보가 완전히 사라져 복원 불가, 서로 다른 미등록 단어가 모두 같은 ID가 되어 의미 구분이 안 됨. BPE는 부분 단어로 쪼개 이 문제를 없앰." },
  ],
  "S:3": [
    { type: "bullets", title: "BPE 의 아이디어: 자주 붙어 나오는 조각을 합친다", lead: "글자 단위에서 시작해, 가장 자주 등장하는 인접 쌍을 하나로 합치는 과정을 반복합니다.", bullets: ["시작 어휘 = 모든 바이트(256개) → 어떤 문자열도 표현 가능 (OOV 없음)", "반복: 말뭉치에서 가장 흔한 쌍 (a, b) 를 찾아 새 토큰 ab 로 등록", "원하는 어휘 크기(GPT-2: 50,257)가 될 때까지 반복", "자주 쓰는 단어 → 토큰 1개, 드문 단어 → 여러 조각", "인코딩은 학습된 병합 규칙을 **같은 순서로** 적용"],
      notes: "[강의 대본] 다음 슬라이드들에서 아주 작은 말뭉치로 병합 과정을 직접 따라갑니다. 숫자는 코드로 계산한 실제 결과입니다." },
    { type: "table", title: "BPE 손 실습용 말뭉치", lead: "단어와 등장 횟수. 단어 끝은 `_` 로 표시합니다.", head: ["단어", "횟수", "글자 단위 분해"], colW: [3, 2, 7.3], rows: Object.entries(corpus).map(([w, c]) => [w, String(c), w.split("").concat("_").join(" ")]) },
    { type: "deriv", title: "BPE 병합 6회 따라가기", lead: "매 단계 가장 많이 등장한 인접 쌍을 합칩니다 (동률이면 사전순).",
      lines: B.map((b, i) => ({ eq: `${i + 1}회: ${b.pair}`, why: `등장 ${b.count}회 · ${b.words.slice(0, 2).join(" | ")} …`, say: `[강의 대본] ${i + 1}번째 병합 결과 단어들은 ${b.words.join(" / ")} 입니다. 학생에게 다음 병합 쌍을 먼저 예측하게 합니다.` })) },
    { type: "table", title: "병합 후 단어 표현", head: ["단어", "6회 병합 후 토큰"], colW: [3, 9.3], rows: B[B.length - 1].words.map((w) => [w.replace(/ /g, "").replace(/_$/, ""), "`" + w.split(" ").join("` `") + "`"]),
      note: "newest·widest 의 공통 접미사 est 가 하나의 토큰이 된 것에 주목하세요.", notes: "[강의 대본] 실제 GPT-2 도 'est', 'ing' 같은 접미사가 토큰입니다. 그래서 처음 보는 단어도 아는 조각으로 표현됩니다." },
    { type: "cards", title: "tiktoken GPT-2 토크나이저의 특징", cards: [
      { h: "바이트 수준", t: ["UTF-8 바이트에서 시작", "한글·이모지도 표현 가능 (여러 토큰)"] },
      { h: "공백 포함", t: ["' world' 처럼 앞 공백이 토큰에 붙음", "그래서 디코드가 원문을 정확히 복원"] },
      { h: "어휘 50,257", t: ["바이트 256 + 병합 50,000 + <|endoftext|> 1", "ID 50256 = endoftext"] }] },
    { type: "table", title: "언어별 토큰 효율 (실습 1-2 결과 다시 보기)", head: ["텍스트", "글자 수", "GPT-2 토큰 수", "글자당 토큰"], colW: [5.0, 2.2, 2.6, 2.5],
      rows: [["영어 문장 예", "22", "4", "0.18"], ["영어 긴 문장 예", "47", "8", "0.17"], ["한국어 문장 예", "21", "46", "2.19"]], note: "GPT-2 는 영어 위주로 학습되어 한국어는 한 글자가 여러 바이트 토큰으로 쪼개집니다 → 같은 문맥 길이에 담기는 내용이 적음." },
    { type: "exercise", id: "2-C", title: "BPE 한 단계 더", q: ["앞 슬라이드의 6회 병합 결과에서 7번째로 합쳐질 쌍은 무엇일까요? 등장 횟수를 세어 답하세요."], hint: ["각 단어의 인접 토큰 쌍을 단어 횟수만큼 더함"],
      answer: (() => { const b = bpe(7)[6]; return `7회차: ${b.pair} (등장 ${b.count}회). 결과: ${b.words.join(" / ")}`; })() },
  ],
  "S:4": [
    { type: "bullets", title: "다음 토큰 예측 = 스스로 만드는 정답", bullets: ["레이블을 사람이 달 필요 없음: 텍스트 자체가 정답", "입력 = 토큰 i … i+L-1, 타깃 = 토큰 i+1 … i+L (한 칸 밀기)", "길이 L 인 입력 하나에 **예측 문제 L 개**가 들어 있음", "이것이 '자기 지도 학습(self-supervised)'", "5장 훈련 루프가 이 (입력, 타깃) 쌍을 그대로 사용"] },
    { type: "grid", title: "한 칸 밀린 입력과 타깃", lead: "max_length=4 인 한 샘플 안의 4개 예측 문제", data: [ids.slice(0, 4), ids.slice(1, 5)], rowLabels: ["입력 x", "타깃 y"], colLabels: ["t0", "t1", "t2", "t3"],
      frames: [0, 1, 2, 3].map((k) => ({ hl: [[0, k], [1, k]], dim: [0, 1, 2, 3].filter((j) => j > k).map((j) => [0, j]), text: [`문맥 ${ids.slice(0, k + 1).join(", ")} → 정답 ${ids[k + 1]}`, k === 3 ? "4개 예측 문제가 한 샘플에" : "회색 = 아직 보면 안 되는 토큰"], say: `[강의 대본] ${k + 1}번째 예측: 앞 ${k + 1}개 토큰을 보고 다음 토큰을 맞힙니다.` })) },
    { type: "grid", title: "stride 에 따른 샘플 비교 (L=4)", lead: "토큰 12개를 stride 1, 2, 4 로 자를 때", data: (() => { const rows = []; [1, 2, 4].forEach((st) => win(4, st).slice(0, 3).forEach((w, k) => rows.push([`s=${st} #${k}`, ...w[0]]))); return rows; })(), colLabels: ["", "x0", "x1", "x2", "x3"],
      frames: [{ text: ["stride=1: 샘플 수 최대, 거의 같은 내용 반복 → 과적합 위험", "stride=4(=L): 겹침 없음, 데이터를 한 번씩만 사용", "이 과목 기본: stride = max_length"] }] },
    { type: "table", title: "샘플 수 계산", lead: "토큰 N 개, 길이 L, stride s 일 때 샘플 수 = ⌊(N − L − 1)/s⌋ + 1 (GPTDatasetV1 의 range 기준)", head: ["N", "L", "s", "샘플 수"], colW: [3, 3, 3, 3.3],
      rows: [[5145, 4, 4], [5145, 256, 256], [5145, 256, 128], [5145, 1024, 1024]].map(([N, L, s]) => [N, L, s, Math.floor((N - L - 1) / s) + 1].map(String)), note: "the-verdict.txt 는 GPT-2 토큰 5,145개. 실제 개수는 len(dataset) 으로 확인하세요." },
    { type: "bullets", title: "DataLoader 옵션 정리", bullets: ["`batch_size`: 한 번에 묶는 샘플 수 — 메모리와 기울기 잡음의 절충", "`shuffle=True`: 에포크마다 순서를 섞음 (훈련용), 검증은 False", "`drop_last=True`: 마지막 작은 배치를 버림 → 손실 값이 튀는 것 방지", "`num_workers`: 데이터 준비 병렬 프로세스 수 (노트북·WSL은 0이 안전)", "반환: (inputs, targets) 각 `[batch_size, max_length]` 정수 텐서"] },
    { type: "exercise", id: "2-D", title: "배치 모양 예측", q: ["`create_dataloader_v1(raw_text, batch_size=8, max_length=4, stride=4)` 의 첫 배치에서", "① inputs.shape ② targets.shape ③ targets[0] 과 inputs[0] 의 관계 ④ 배치 전체에 들어 있는 예측 문제 수"], hint: ["한 샘플 = L 개 예측"],
      answer: "① torch.Size([8, 4]) ② torch.Size([8, 4]) ③ targets[0] = inputs[0] 를 한 칸 왼쪽으로 민 것(+다음 토큰) ④ 8 × 4 = 32개" },
  ],
  "S:5": [
    { type: "grid", title: "임베딩 층 = 행 고르기", lead: "nn.Embedding(6, 3) 의 가중치 행렬 (무작위 예시). ID 를 넣으면 그 번호의 행을 꺼냅니다.", data: E, rowLabels: ["ID 0", "ID 1", "ID 2", "ID 3", "ID 4", "ID 5"], colLabels: ["d0", "d1", "d2"], fmt: 2,
      frames: [{ hlRow: 3, text: ["입력 ID 3 → 4번째 행 반환", "곱셈 없이 '조회(lookup)'만"] }, { hl: [[2, 0], [2, 1], [2, 2], [3, 0], [3, 1], [3, 2], [5, 0], [5, 1], [5, 2]], text: ["입력 [2, 3, 5] → 3×3 텐서", "같은 ID가 두 번 나오면 같은 행을 두 번 꺼냄", "역전파 때 사용된 행만 업데이트"] }] },
    { type: "deriv", title: "임베딩 = 원-핫 × 가중치 행렬", lead: "조회와 행렬 곱이 같은 결과임을 확인",
      lines: [
        { eq: "ID 3 → 원-핫 e₃ = [0, 0, 0, 1, 0, 0]", why: "어휘 6개" },
        { eq: "e₃ · W   (1×6 · 6×3)", why: "행렬 곱" },
        { eq: `= W[3] = [${E[3].join(", ")}]`, why: "1인 위치의 행만 남음" },
        { eq: "Embedding(ID) ≡ Linear(one_hot(ID))", why: "같은 결과, 조회가 훨씬 빠름 (보너스 노트북)", say: "[강의 대본] 원-핫 벡터를 실제로 만들면 5만 차원이므로 낭비입니다. 그래서 조회 방식을 씁니다." }] },
    { type: "bullets", title: "왜 위치 정보가 필요한가", bullets: ["셀프 어텐션은 토큰 **집합**을 다룸: 순서를 바꿔도 같은 가중치 계산", "'dog bites man' 과 'man bites dog' 가 구별되지 않음", "→ 각 위치에 고유한 벡터를 더해 순서를 알려 줌", "절대 위치(GPT-2): 0, 1, 2 … 각 번호마다 학습되는 벡터", "상대 위치(RoPE 등 최신 모델): 토큰 사이 거리를 직접 반영"], side: { title: "핵심 식", text: ["입력 = 토큰 임베딩 + 위치 임베딩", "모양이 같아야 더할 수 있음 → 둘 다 d 차원"] } },
    { type: "grid", title: "토큰 임베딩 + 위치 임베딩 손계산", lead: "토큰 ID [2, 3, 5, 2] 와 위치 0~3 (d=3)", data: [2, 3, 5, 2].map((id, p) => [...E[id].map((v) => M.r(v, 2)), "+", ...P[p].map((v) => M.r(v, 2)), "=", ...E[id].map((v, k) => M.r(v + P[p][k], 2))]), rowLabels: ["pos0 id2", "pos1 id3", "pos2 id5", "pos3 id2"], colLabels: ["tok0", "tok1", "tok2", "", "pos0", "pos1", "pos2", "", "in0", "in1", "in2"],
      frames: [{ hl: [[0, 8], [0, 9], [0, 10], [3, 8], [3, 9], [3, 10]], text: ["같은 ID 2 가 위치 0, 3 에 나옴", "토큰 임베딩은 같지만 더한 결과는 다름", "→ 모델이 위치를 구분"] }] },
    { type: "shapes", title: "2장 최종 모양 정리", lead: "batch=8, max_length=4, output_dim=256", flow: [{ op: "inputs", shape: "[8, 4] int" }, { op: "token_embedding", shape: "[8, 4, 256]" }, { op: "pos_embedding(arange(4))", shape: "[4, 256]" }, { op: "브로드캐스팅 합", shape: "[8, 4, 256]" }],
      points: ["위치 임베딩 [4, 256] 은 배치 8개에 같은 값이 더해짐 (브로드캐스팅)", "GPT-2 는 context_length=1024 → 위치 임베딩 1024×768", "이 [8, 4, 256] 텐서가 3장 어텐션의 입력"] },
    { type: "exercise", id: "2-E", title: "파라미터 수 세기", q: ["GPT-2 small (어휘 50,257, d=768, 문맥 1,024) 의", "① 토큰 임베딩 파라미터 수 ② 위치 임베딩 파라미터 수 ③ 전체 124M 중 비율"], hint: ["행 × 열"],
      answer: "① 50,257 × 768 = 38,597,376 ② 1,024 × 768 = 786,432 ③ 약 39.4M / 124M ≈ 32% (GPT-2 는 출력층과 가중치를 공유해 실제 124M 에 한 번만 포함)" },
    { type: "exercise", id: "2-F", title: "문맥 길이를 넘으면?", q: ["위치 임베딩을 `nn.Embedding(4, 256)` 으로 만들었는데 길이 6 인 입력을 넣으면 어떤 오류가 나나요? GPT-2 에서 이 제한은 어디서 다시 등장하나요?"], hint: ["index out of range"],
      answer: "IndexError: index out of range in self (위치 4, 5 가 없음). GPT-2 는 context_length=1024 를 넘는 입력을 처리할 수 없으므로 4·5장 생성 함수에서 idx[:, -context_size:] 로 최근 토큰만 잘라 넣습니다." },
  ],

  "E:1": [
    { type: "grid", title: "정규식을 한 단계씩 바꿔 보기", lead: "예문: Hello, world. Is this-- a test?", data: (() => { const t = "Hello, world. Is this-- a test?"; const R = [/(\s)/, /([,.]|\s)/, /([,.:;?_!"()']|--|\s)/]; return R.map((re) => { const o = t.split(re).map((x) => x.trim()).filter(Boolean); while (o.length < 10) o.push(""); return o.slice(0, 10); }); })(), rowLabels: ["공백만", "+ , .", "최종"], colLabels: ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
      frames: [{ hlRow: 0, text: ["공백에서만 자르면 구두점이 단어에 붙음", "'Hello,' 와 'Hello' 가 다른 토큰 → 어휘 낭비"] }, { hlRow: 1, text: ["쉼표·마침표를 분리", "'this--', 'test?' 는 아직 붙어 있음"] }, { hlRow: 2, text: ["모든 구두점과 -- 를 분리 → 10개 토큰", "슬라이드 2.2의 최종 규칙"] }] },

    { type: "grid", title: "2차원 장난감 임베딩으로 보는 '의미 거리'", lead: "학습이 잘 된 임베딩이라면 비슷한 단어끼리 가까이 모입니다 (값은 설명용 예시).", data: [["cat", 0.9, 0.8], ["dog", 0.85, 0.75], ["kitten", 0.95, 0.7], ["car", -0.6, 0.9], ["truck", -0.7, 0.85], ["apple", 0.1, -0.9]], colLabels: ["단어", "x", "y"],
      frames: [{ hl: [[0, 0], [1, 0], [2, 0]], text: ["동물 무리: x 가 크고 y 도 큼"] }, { hl: [[3, 0], [4, 0]], text: ["탈것 무리: x 가 음수"] }, { hl: [[5, 0]], text: ["과일은 다른 방향", "실제 임베딩은 수백 차원이라 직접 볼 수 없어 PCA·t-SNE 로 2차원에 투영해 봄"] }] },
    { type: "deriv", title: "코사인 유사도 손계산", lead: "cos(a, b) = a·b / (|a|·|b|)  — 방향이 같을수록 1",
      lines: [["cat", "dog", [0.9, 0.8], [0.85, 0.75]], ["cat", "car", [0.9, 0.8], [-0.6, 0.9]], ["cat", "apple", [0.9, 0.8], [0.1, -0.9]]].map(([a, b, u, v]) => { const c = M.dot(u, v) / Math.sqrt(M.dot(u, u) * M.dot(v, v)); return { eq: `cos(${a}, ${b}) = ${M.r(c, 3)}`, why: `내적 ${M.r(M.dot(u, v), 3)} / (${M.r(Math.sqrt(M.dot(u, u)), 3)} × ${M.r(Math.sqrt(M.dot(v, v)), 3)})`, say: `[강의 대본] ${a} 와 ${b} 의 코사인 유사도는 ${M.r(c, 3)} 입니다. 1에 가까울수록 비슷하고 음수면 반대 방향입니다.` }; }) },
    { type: "exercise", id: "2-J", title: "유사도 계산", q: ["앞의 장난감 임베딩에서 kitten 과 가장 가까운 단어를 코사인 유사도로 찾으세요.", "파이토치로는 어떤 함수를 쓰면 되나요?"], hint: ["`torch.nn.functional.cosine_similarity`"],
      answer: (() => { const k = [0.95, 0.7]; const W = { cat: [0.9, 0.8], dog: [0.85, 0.75], car: [-0.6, 0.9], truck: [-0.7, 0.85], apple: [0.1, -0.9] }; const sc = Object.entries(W).map(([w, v]) => [w, M.dot(k, v) / Math.sqrt(M.dot(k, k) * M.dot(v, v))]).sort((a, b) => b[1] - a[1]); return sc.map(([w, c]) => `${w} ${M.r(c, 3)}`).join(", ") + " → 가장 가까운 단어: " + sc[0][0] + ". 파이토치: F.cosine_similarity(a, b, dim=-1)"; })() },
    { type: "bullets", title: "실제 데이터 정제에서 생각할 것", bullets: ["인코딩: 파일은 `encoding=\"utf-8\"` 로 열기 (윈도 기본 cp949 와 충돌)", "줄바꿈·탭: 문단 구조를 남길지 결정", "중복 문서 제거: 같은 글이 여러 번 있으면 모델이 외워 버림", "개인정보·저작권 데이터 필터링: 공개 LLM 데이터셋의 중요한 과정", "이 과목은 공개 도메인 단편 소설 한 편으로 원리만 익힘"] },
  ],
  "E:2": [

    { type: "grid", wide: true, title: "어휘 사전 실제로 들여다보기", lead: `the-verdict.txt 의 고유 토큰 ${VOC.length}개를 정렬해 번호를 매긴 결과 (파이썬 sorted 와 같은 순서)`, data: [0, 1, 2, 3, 4, 5].map((r) => [0, 1, 2, 3].map((c) => { const i = [0, 6, 12, 18][c] + r; return `${i}: ${VOC[i]}`; })),
      frames: [{ text: ["앞쪽: 구두점과 숫자, 대문자로 시작하는 단어가 먼저 (문자 코드 순)", "슬라이드 2.3 출력과 비교해 보세요"] }, { lead: "어휘 사전의 마지막 부분", data: [0, 1, 2, 3, 4, 5].map((r) => [0, 1, 2, 3].map((c) => { const i = VOC.length - 24 + c * 6 + r; return `${i}: ${VOC[i]}`; })), text: ["끝부분: 소문자 단어", "여기에 <|endoftext|>, <|unk|> 를 붙이면 1130, 1131"] }] },
    { type: "bullets", title: "토크나이저 클래스 설계 포인트", bullets: ["생성자에서 어휘를 받아 **정방향·역방향 사전**을 모두 만들어 둠", "`encode`·`decode` 는 서로의 역함수가 되도록 테스트로 확인", "전처리 규칙(정규식)은 encode 와 decode 가 공유해야 함", "실무에서는 직접 만들지 않고 검증된 라이브러리(tiktoken, sentencepiece) 사용", "직접 만들어 보는 이유: 모델 입력이 결국 정수 목록이라는 감각을 얻기 위해"] },
    { type: "exercise", id: "2-N", title: "왕복 테스트 작성", q: ["`SimpleTokenizerV1` 에 대해 'encode 후 decode 하면 원문으로 돌아온다'를 확인하는 테스트 함수를 작성하세요.", "원문으로 정확히 돌아오지 않는 입력 예를 하나 찾고 이유를 설명하세요."], hint: ["공백이 여러 개인 문장", "줄바꿈"],
      answer: "def test_roundtrip(tok, text): assert tok.decode(tok.encode(text)) == text. 실패 예: 'Hello,  world' (공백 2개) 또는 줄바꿈이 있는 문장 — 정규식 분할 후 공백 토큰을 버리고 decode 가 ' '.join 으로 공백 1개만 넣기 때문. tiktoken 은 공백을 토큰에 포함해 정확히 복원됨." },
    { type: "table", title: "the-verdict.txt 어휘 통계", head: ["항목", "값", "의미"], colW: [3.6, 2.4, 6.3],
      rows: [["원문 글자 수", "20,479", "작은 단편 소설 한 편"], ["정규식 토큰 수", "4,690", "공백 제외 토큰"], ["고유 토큰(어휘)", "1,130", "SimpleTokenizerV1"], ["특수 토큰 추가 후", "1,132", "<|endoftext|>, <|unk|>"], ["GPT-2 BPE 토큰 수", "5,145", "같은 글을 tiktoken 으로"]],
      note: "값은 슬라이드 코드 실행 결과로 확인하세요 (len(vocab), len(enc.encode(raw_text)))." },
    { type: "flow", title: "SimpleTokenizerV2 의 encode 동작", nodes: [{ t: "텍스트", sub: "str" }, { t: "정규식 분할", sub: "re.split" }, { t: "공백 제거", sub: "strip" }, { t: "OOV → <|unk|>", sub: "vocab 확인" }, { t: "ID 변환", sub: "str_to_int" }],
      frames: [1, 3, 4].map((i) => ({ hl: i, text: [{ 1: "구두점·공백 기준으로 자르기 (V1과 동일)", 3: "어휘에 없으면 '<|unk|>' 로 바꿈 — V2에서 추가된 줄", 4: "딕셔너리 조회로 정수 목록 반환" }[i]] })) },
    { type: "exercise", id: "2-H", title: "문서 합치기", q: ["두 문장 \"Hello, do you like tea?\" 와 \"In the sunlit terraces of the palace.\" 를 `<|endoftext|>` 로 이어 V2 로 인코드할 때 생기는 ID 목록에서 1131(unk)과 1130(endoftext)이 각각 몇 번 나오나요? (예제 어휘 기준)"], hint: ["Hello, palace 는 어휘에 없음"],
      answer: "<|unk|>(1131) 2번 (Hello, palace), <|endoftext|>(1130) 1번. 출력 예: [1131, 5, 355, 1126, 628, 975, 10, 1130, 55, 988, 956, 984, 722, 988, 1131, 7]" },
  ],
  "E:3": [
    { type: "deriv", title: "바이트 수준: 한글 한 글자가 여러 토큰이 되는 이유", lead: "BPE 는 글자가 아니라 UTF-8 바이트에서 출발합니다.",
      lines: [
        { eq: "'A' → 0x41 (1바이트)", why: "영문자는 1바이트" },
        { eq: `'안' → ${[...Buffer.from("안")].map((b) => "0x" + b.toString(16).toUpperCase()).join(" ")} (3바이트)`, why: "한글 음절은 3바이트" },
        { eq: `'안녕' → ${Buffer.from("안녕").length}바이트`, why: "영어 위주 병합 규칙에는 한글 조합이 적음" },
        { eq: "→ 바이트마다 토큰 1~2개", why: "그래서 한국어는 글자당 2개 이상 토큰", say: "[강의 대본] 한국어 특화 모델은 한국어 말뭉치로 BPE 를 다시 학습해 이 비율을 크게 줄입니다." }] },
    { type: "flow", title: "학습된 BPE 로 새 단어 인코딩하기", lead: "예: 학습 때 없던 단어 'lowest'", nodes: [{ t: "l o w e s t _", sub: "글자 분해" }, { t: "병합 규칙 1 적용" }, { t: "병합 규칙 2…" }, { t: "더 합칠 쌍 없음" }, { t: "최종 토큰", sub: "예: low + est_" }],
      frames: [{ hl: 0, text: ["모든 글자는 기본 어휘에 있으므로 출발 가능"] }, { hl: 2, text: ["학습 순서대로 규칙을 적용 (가장 먼저 배운 병합이 우선)"] }, { hl: 4, text: ["처음 보는 단어도 아는 조각 low, est 로 표현", "→ <|unk|> 가 필요 없음"] }] },
    { type: "bullets", title: "어휘 크기의 절충", bullets: ["어휘가 작으면(예: 바이트 256개): 문장이 매우 길어짐 → 문맥 길이 낭비, 계산량 ↑", "어휘가 크면(예: 25만): 임베딩·출력층 파라미터 ↑, 드문 토큰은 학습 부족", "GPT-2 50,257 / GPT-4 계열 약 10만 / 다국어 모델 25만 이상", "한국어 서비스라면 한국어 비율이 높은 데이터로 학습한 토크나이저를 고려", "출력층 크기 = 어휘 크기 (4장 out_head)"] },
    { type: "exercise", id: "2-I", title: "tiktoken 관찰", q: ["tiktoken 으로 다음을 인코드하고 토큰별로 디코드해 보세요: ' hello', 'hello', 'Hello', ' HELLO', '12345', '안녕하세요'.", "공백·대소문자·숫자·한글에서 관찰한 규칙을 세 줄로 정리하세요."], hint: ["[enc.decode([t]) for t in enc.encode(s)]"],
      answer: "예상 관찰: ① 앞 공백 포함 여부로 다른 토큰(' hello' ≠ 'hello') ② 대소문자마다 다른 토큰, 대문자 전체는 여러 조각 ③ 숫자는 몇 자리씩 묶여 쪼개짐 ④ 한글은 바이트 단위 조각이 많아 디코드한 개별 토큰이 깨진 문자로 보일 수 있음." },
  ],
  "E:4": [
    { type: "flow", title: "GPTDatasetV1 의 내부", nodes: [{ t: "__init__: 전체 텍스트 인코드", sub: "token_ids" }, { t: "for i in range(0, N-L, stride)" }, { t: "input_chunk = ids[i : i+L]" }, { t: "target_chunk = ids[i+1 : i+L+1]" }, { t: "텐서로 저장", sub: "input_ids, target_ids" }, { t: "__getitem__(k): k번째 쌍 반환" }], vertical: true,
      frames: [{ hl: 1, h: "range 의 끝", text: ["N-L 까지 → 타깃의 마지막 인덱스 i+L 이 범위 안", "마지막 일부 토큰은 버려질 수 있음"] }, { hl: 3, h: "한 칸 밀기", text: ["슬라이스 시작만 +1", "입력과 타깃 길이는 둘 다 L"] }, { hl: 5, h: "DataLoader 와의 약속", text: ["`__len__` 과 `__getitem__` 만 있으면 DataLoader 가 배치로 묶어 줌", "부록 A.6 에서 같은 패턴"] }] },
    { type: "grid", title: "배치 하나 들여다보기 (batch=3, L=4, stride=4)", data: win(4, 4).slice(0, 3).map((w) => [...w[0], "→", ...w[1]]), rowLabels: ["샘플0", "샘플1", "샘플2"], colLabels: ["x0", "x1", "x2", "x3", "", "y0", "y1", "y2", "y3"],
      frames: [{ hl: [[0, 3], [1, 0]], text: ["샘플0 의 마지막 입력 다음 토큰이 샘플1 의 첫 입력", "stride=L 이면 겹침 없이 이어짐"] }] },

    { type: "grid", title: "stride=1 일 때 샘플이 겹치는 모습", data: win(4, 1).slice(0, 5).map((w) => w[0]), rowLabels: ["샘플0", "샘플1", "샘플2", "샘플3", "샘플4"], colLabels: ["x0", "x1", "x2", "x3"],
      frames: [{ hl: [[0, 1], [1, 0]], text: ["같은 토큰 367 이 샘플0 의 2번째, 샘플1 의 1번째에 등장"] }, { hl: [[0, 3], [1, 2], [2, 1], [3, 0]], text: ["토큰 1464 는 4개 샘플에 모두 등장", "작은 데이터에서 stride=1 은 같은 내용을 여러 번 학습 → 과적합"] }] },
    { type: "exercise", id: "2-K", title: "샘플 수 직접 세기", q: ["토큰 12개 [40, 367, …, 7026] 에 L=4 로 stride 1, 2, 3, 4 를 적용하면 GPTDatasetV1 은 각각 몇 개의 샘플을 만드나요?"], hint: ["range(0, N - L, stride)"],
      answer: [1, 2, 3, 4].map((st) => `stride ${st}: ${win(4, st).length}개`).join(", ") + " (range(0, 8, stride) 의 원소 수)" },
    { type: "table", title: "배치 크기 고르기", head: ["batch_size", "장점", "단점"], colW: [2.2, 5.0, 5.1],
      rows: [["1~2", "메모리 적게 사용", "기울기 잡음 큼, GPU 활용 낮음"], ["8~32", "이 과목의 기본 범위", "노트북 CPU 에서도 무난"], ["수백~수천", "안정적인 기울기, 빠른 처리량", "GPU 메모리 많이 필요, 학습률 조정 필요"]] },
  ],
  "E:5": [
    { type: "grid", title: "사인·코사인 위치 인코딩 (원래 트랜스포머)", lead: "PE(pos, 2i) = sin(pos/10000^(2i/d)), PE(pos, 2i+1) = cos(…) — d=6 예시", data: [0, 1, 2, 3, 4].map((pos) => [0, 1, 2, 3, 4, 5].map((j) => { const i = Math.floor(j / 2); const a = pos / Math.pow(10000, (2 * i) / 6); return M.r(j % 2 ? Math.cos(a) : Math.sin(a), 3); })), rowLabels: ["pos0", "pos1", "pos2", "pos3", "pos4"], colLabels: ["sin0", "cos0", "sin1", "cos1", "sin2", "cos2"], fmt: 3,
      frames: [{ hlCol: 0, text: ["앞쪽 차원: 빠르게 변하는 파동", "뒤쪽 차원: 천천히 변함", "학습 없이 계산으로 정해짐 → 긴 길이에도 정의 가능"] }, { text: ["GPT-2 는 이 방식 대신 **학습되는** 위치 임베딩 사용", "둘 다 '토큰 임베딩에 더한다'는 점은 같음"] }] },

    { type: "exercise", id: "2-L", title: "위치 임베딩 없이 순서 구분하기?", q: ["위치 임베딩을 빼고 'dog bites man' 과 'man bites dog' 를 3장의 가중치 없는 셀프 어텐션에 넣으면 각 토큰의 문맥 벡터는 어떻게 되나요?"], hint: ["토큰 집합이 같음", "가중 평균은 순서와 무관"],
      answer: "두 문장의 토큰 집합이 같으므로, 같은 토큰(예: dog)의 문맥 벡터가 두 문장에서 정확히 같습니다. 출력은 순서만 바뀐 같은 벡터 집합 → 모델은 누가 누구를 물었는지 구분할 수 없습니다. 위치 임베딩을 더하면 같은 단어라도 위치에 따라 다른 입력이 되어 구분됩니다." },
    { type: "exercise", id: "2-M", title: "미니 프로젝트: 나만의 데이터 로더", level: "과제", q: ["공개 도메인 영어 소설 한 편(예: Project Gutenberg)을 내려받아", "① GPT-2 토큰 수 ② L=256, stride=128 일 때 샘플 수 ③ 훈련 90% / 검증 10% 로 나눈 두 DataLoader ④ 첫 배치의 입력·타깃 디코드 결과 를 보고서로 제출하세요."], hint: ["5장 5.1.3 의 분할 코드를 미리 참고", "파일 인코딩 utf-8"],
      answer: "평가 기준: 토큰 수·샘플 수 계산이 식과 일치, 분할 비율 정확, 디코드 결과에서 타깃이 한 토큰 밀려 있는지 확인. 5장에서 이 로더로 직접 훈련해 볼 수 있음." },
    { type: "table", title: "위치 정보 방식 비교", head: ["방식", "예", "학습", "긴 문맥 확장"], colW: [3.0, 3.6, 2.0, 3.7],
      rows: [["학습 절대 위치", "GPT-2, BERT", "○", "학습한 길이까지만"], ["사인·코사인 절대", "원 트랜스포머", "×", "계산상 가능, 성능은 제한"], ["회전 위치(RoPE)", "Llama 계열", "×", "보간 기법으로 확장"], ["ALiBi", "일부 모델", "×", "점수에 거리 패널티 → 확장 용이"]] },
    { type: "deriv", title: "브로드캐스팅으로 위치 임베딩 더하기", lines: [
      { eq: "token_embeddings: [8, 4, 256]", why: "배치 8, 길이 4" },
      { eq: "pos_embeddings:   [4, 256]", why: "arange(4) 조회" },
      { eq: "→ 앞쪽에 크기 1 축이 있다고 간주 [1, 4, 256]", why: "브로드캐스팅 규칙: 뒤에서부터 맞춤" },
      { eq: "합: [8, 4, 256]", why: "8개 샘플 모두에 같은 위치 벡터가 더해짐" }] },
  ],
  end: [
    { type: "table", title: "2장 개념 지도", head: ["개념", "한 줄 정의", "코드", "다음에 쓰는 곳"], colW: [2.4, 4.6, 2.9, 2.4],
      rows: [["토큰화", "텍스트를 단위 조각으로 자르기", "`re.split`, tiktoken", "모든 장"], ["어휘 사전", "토큰 ↔ 정수 대응표", "`vocab`", "2.3~2.5"], ["BPE", "자주 붙는 조각을 합쳐 만든 부분 단어 어휘", "`tiktoken.get_encoding`", "5~7장"], ["슬라이딩 윈도", "입력과 한 칸 밀린 타깃 만들기", "`GPTDatasetV1`", "5장 훈련"], ["임베딩", "ID → 학습 가능한 벡터", "`nn.Embedding`", "4장 GPT"], ["위치 임베딩", "순서 정보를 더함", "`torch.arange`", "4장 GPT"]] },
    { type: "exercise", id: "2-G", title: "종합: 파이프라인 직접 조립", q: ["자신이 고른 영어 텍스트 파일로 다음을 한 번에 출력하는 함수 `inspect(text, L, s)` 를 작성하세요.", "① 글자 수와 GPT-2 토큰 수 ② 샘플 수 ③ 첫 샘플의 입력·타깃을 디코드한 문자열 ④ 임베딩 후 첫 배치 모양 (d=256)"], hint: ["tiktoken, GPTDatasetV1, DataLoader, nn.Embedding 순서로"],
      answer: "예시 구조: enc = tiktoken.get_encoding('gpt2'); ids = enc.encode(text); ds = GPTDatasetV1(text, enc, L, s); x, y = ds[0]; print(len(text), len(ids), len(ds)); print(enc.decode(x.tolist()), '|', enc.decode(y.tolist())); emb = nn.Embedding(50257, 256)(x.unsqueeze(0)) + nn.Embedding(L, 256)(torch.arange(L)); print(emb.shape) → [1, L, 256]", level: "종합" },
  ],
};
