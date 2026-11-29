// 4장 확장: GPT 구조 — 개념 해설, 손계산, 단계 그림, 연습문제 (강의용으로 새로 작성)
const M = require("./_math");
const C = { vocab: 50257, ctx: 1024, d: 768, h: 12, L: 12 };
const per = (d) => ({ attn: 3 * d * d + 3 * d + d * d + d, ffn: d * 4 * d + 4 * d + 4 * d * d + d, ln: 2 * 2 * d });
const fmtN = (n) => n.toLocaleString("en-US");
const blk = per(C.d);
const blockTotal = blk.attn + blk.ffn + blk.ln;
const emb = C.vocab * C.d + C.ctx * C.d;
const total = emb + C.L * blockTotal + 2 * C.d + C.vocab * C.d;
const x = [1.0, 2.0, 3.0, 6.0];
const mu = M.mean(x), vr = M.variance(x), eps = 1e-5;
const ln = x.map((v) => (v - mu) / Math.sqrt(vr + eps));
const sizes = { "small": [768, 12, 12], "medium": [1024, 24, 16], "large": [1280, 36, 20], "XL": [1600, 48, 25] };

module.exports = {
  start: [
    { type: "flow", title: "GPT 모델 전체 지도", lead: "이 장에서 아래 상자를 하나씩 직접 구현해 쌓습니다.", vertical: true,
      nodes: [{ t: "토큰 ID [b, n]" }, { t: "토큰 임베딩 + 위치 임베딩 → 드롭아웃", sub: "2장" }, { t: "트랜스포머 블록 × 12", sub: "LayerNorm → MHA → 잔차 / LayerNorm → FFN → 잔차" }, { t: "최종 LayerNorm", sub: "4.2" }, { t: "출력층 Linear(768 → 50257)", sub: "로짓 [b, n, 50257]" }, { t: "다음 토큰 선택", sub: "4.7 생성" }],
      frames: [{ hl: 1, h: "입력", text: ["2장에서 만든 임베딩 단계", "드롭아웃은 훈련 때만"] }, { hl: 2, h: "핵심 반복 단위", text: ["3장 MHA + 이 장의 LayerNorm·GELU·FFN·잔차", "GPT-2 small 은 12번 반복"] }, { hl: 4, h: "출력", text: ["토큰마다 어휘 크기만큼의 점수", "소프트맥스를 하면 다음 토큰 확률"] }] },
    { type: "table", title: "GPT_CONFIG_124M 항목 풀이", head: ["키", "값", "의미", "바꾸면"], colW: [2.8, 1.4, 4.4, 3.7],
      rows: [["vocab_size", "50257", "어휘 크기 (BPE)", "임베딩·출력층 크기 변화"], ["context_length", "1024", "최대 입력 토큰 수", "위치 임베딩 크기, 어텐션 n²"], ["emb_dim", "768", "임베딩 차원 d", "거의 모든 행렬 크기"], ["n_heads", "12", "헤드 수", "head_dim = 768/12 = 64"], ["n_layers", "12", "블록 수", "파라미터·연산량 선형 증가"], ["drop_rate", "0.1", "드롭아웃 비율", "과적합 억제 정도"], ["qkv_bias", "False", "Q·K·V 편향 사용", "5장 GPT-2 로드 시 True"]] },
  ],

  "S:1": [
    { type: "bullets", title: "구현 전략: 뼈대부터, 부품은 나중에", bullets: ["DummyGPTModel: 전체 흐름(임베딩 → 블록 → 출력)을 **빈 부품**으로 먼저 연결", "모양이 맞는지 확인한 뒤 LayerNorm, FFN, 블록을 하나씩 진짜로 교체", "부품마다 '입력과 같은 모양을 내는가'를 단위 테스트", "실무 대형 코드도 같은 방식: 인터페이스 → 구현 → 통합", "이 장의 슬라이드 순서가 바로 이 교체 순서"], side: { title: "확인 습관", text: ["각 부품 뒤에 `print(out.shape)`", "기대 모양을 주석으로 먼저 적기"] } },
    { type: "flow", title: "DummyGPTModel 의 데이터 흐름", nodes: [{ t: "in_idx [2, 4]" }, { t: "tok_emb + pos_emb", sub: "[2, 4, 768]" }, { t: "DummyTransformerBlock × 12", sub: "그대로 통과" }, { t: "DummyLayerNorm", sub: "그대로 통과" }, { t: "out_head", sub: "[2, 4, 50257]" }],
      frames: [{ hl: 2, text: ["지금은 아무 계산도 하지 않는 자리 표시자", "나중에 진짜 TransformerBlock 으로 교체"] }, { hl: 4, text: ["토큰 4개 각각에 대해 50,257개 점수", "모양이 맞으면 뼈대 완성"] }] },
    { type: "exercise", id: "4-F", title: "모양 먼저 예측하기", q: ["배치 3, 문장 길이 7 인 입력을 DummyGPTModel(GPT_CONFIG_124M) 에 넣으면", "① 임베딩 후 ② 블록 통과 후 ③ 최종 출력 모양은?"], hint: ["배치와 길이는 끝까지 유지"],
      answer: "① [3, 7, 768] ② [3, 7, 768] ③ [3, 7, 50257]" },
  ],
  "E:2": [
    { type: "grid", title: "배치에 LayerNorm 적용 (2개 샘플 × 5차원)", lead: "각 행(토큰)마다 따로 평균·분산을 계산합니다.", data: (() => { const g = M.rng(5); const X = [0, 1].map(() => [0, 1, 2, 3, 4].map(() => M.r(g() * 2, 2))); return X.flatMap((row) => { const m = M.mean(row), v = M.variance(row); return [row, row.map((x) => M.r((x - m) / Math.sqrt(v + 1e-5), 3))]; }); })(), rowLabels: ["샘플0 원본", "샘플0 정규화", "샘플1 원본", "샘플1 정규화"], colLabels: ["f0", "f1", "f2", "f3", "f4"],
      frames: [{ hlRow: 1, text: ["샘플0 의 평균·분산으로만 계산", "정규화 후 평균 0, 분산 1"] }, { hlRow: 3, text: ["샘플1 은 자기 값으로 따로 정규화", "→ 배치의 다른 샘플에 영향받지 않음"] }] },

    { type: "deriv", title: "LayerNorm.forward 한 줄씩 읽기", lines: [
      { eq: "mean = x.mean(dim=-1, keepdim=True)", why: "마지막 축(특징) 평균, 모양 [b, n, 1]", say: "[강의 대본] keepdim=True 덕분에 뒤에서 x 와 바로 뺄 수 있습니다." },
      { eq: "var = x.var(dim=-1, keepdim=True, unbiased=False)", why: "같은 축 분산", say: "[강의 대본] unbiased=False 로 n 으로 나눕니다." },
      { eq: "norm_x = (x - mean) / torch.sqrt(var + self.eps)", why: "정규화", say: "[강의 대본] 브로드캐스팅으로 [b, n, d] 와 [b, n, 1] 이 계산됩니다." },
      { eq: "return self.scale * norm_x + self.shift", why: "학습 가능한 크기·이동 (d 차원)", say: "[강의 대본] scale, shift 는 nn.Parameter 이므로 옵티마이저가 업데이트합니다." }] },
    { type: "bullets", title: "ε(epsilon) 과 scale·shift 의 역할", bullets: ["ε = 1e-5: 모든 값이 같아 분산이 0일 때 0으로 나누기를 막음", "scale(γ)·shift(β): 정규화로 잃은 '크기와 위치'를 모델이 필요한 만큼 되찾게 함", "초기값 γ=1, β=0 → 처음에는 순수 정규화", "둘 다 d 차원 벡터 → LayerNorm 하나당 2d 파라미터", "GPT-2 체크포인트에서는 g(=scale), b(=shift) 이름으로 저장 (5장)"] },
  ],
  "E:3": [
    { type: "table", title: "도함수 비교: 기울기가 어떻게 흐르나", head: ["x", "ReLU′(x)", "GELU′(x) (수치 미분)"], colW: [3, 4.6, 4.7],
      rows: [-2, -1, -0.5, -0.1, 0.1, 0.5, 1, 2].map((v) => { const h = 1e-4; return [String(v), v > 0 ? "1" : "0", M.r((M.gelu(v + h) - M.gelu(v - h)) / (2 * h), 4).toFixed(4)]; }), note: "ReLU 는 음수에서 기울기 0 → 그 뉴런은 학습 신호를 못 받음. GELU 는 음수에서도 작은 기울기가 남습니다." },
    { type: "shapes", title: "FeedForward 모양 추적", lead: "batch=2, tokens=3, emb_dim=768", flow: [{ op: "x", shape: "[2, 3, 768]" }, { op: "Linear(768, 3072)", shape: "[2, 3, 3072]" }, { op: "GELU", shape: "[2, 3, 3072]" }, { op: "Linear(3072, 768)", shape: "[2, 3, 768]" }],
      points: ["nn.Linear 는 마지막 축에만 작용 → 앞의 [2, 3] 은 그대로", "토큰 6개가 같은 가중치를 공유하며 따로 변환됨", "중간 3072 차원 활성화가 메모리를 많이 차지 (훈련 시)"] },
    { type: "exercise", id: "4-G", title: "GELU 값 손계산", q: ["GELU 근사식으로 x = 1 과 x = −1 의 값을 소수 넷째 자리까지 구하세요.", "√(2/π) ≈ 0.7979"], hint: ["tanh(0.7979 × (1 + 0.044715)) 계산"],
      answer: `GELU(1) ≈ ${M.r(M.gelu(1), 4)}, GELU(−1) ≈ ${M.r(M.gelu(-1), 4)}. 참고로 GELU(x) − GELU(−x) = x 가 성립합니다: ${M.r(M.gelu(1) - M.gelu(-1), 4)}` },
  ],
  "E:4": [
    { type: "flow", title: "잔차 경로를 따라가기", lead: "블록 3개를 지날 때 원래 입력 x₀ 가 어떻게 전달되는지", nodes: [{ t: "x₀" }, { t: "x₁ = x₀ + F₁(x₀)" }, { t: "x₂ = x₁ + F₂(x₁)" }, { t: "x₃ = x₂ + F₃(x₂)" }, { t: "= x₀ + F₁ + F₂ + F₃" }],
      frames: [{ hl: 4, text: ["출력은 입력에 '수정 사항'을 계속 더한 것", "각 블록은 전체를 다시 만드는 대신 **필요한 변화만** 학습", "역전파 때 x₀ 까지 기울기가 바로 전달"] }] },
    { type: "exercise", id: "4-H", title: "잔차의 조건", q: ["x + F(x) 가 가능하려면 F 의 출력 모양은 어때야 하나요?", "만약 FFN 이 768 → 1024 로 차원을 바꾼다면 어떻게 잔차를 유지할 수 있을까요?"], hint: ["투영(projection) 층"],
      answer: "F(x) 는 x 와 같은 모양이어야 더할 수 있습니다. 차원이 바뀌면 x 쪽에도 Linear(768, 1024) 같은 투영을 적용해 모양을 맞춰야 합니다(ResNet 의 projection shortcut). GPT 는 모든 블록이 모양을 유지하도록 설계해 이 문제를 피합니다." },
  ],
  "E:5": [
    { type: "table", title: "GPT-2 small 파라미터는 어디에 있나", head: ["구성", "개수", "비율"], colW: [4.5, 4, 3.8],
      rows: [["토큰 임베딩", C.vocab * C.d], ["위치 임베딩", C.ctx * C.d], ["어텐션(12블록)", blk.attn * 12], ["FFN(12블록)", blk.ffn * 12], ["LayerNorm", 2 * C.d * 25], ["출력층", C.vocab * C.d]].map(([k, v]) => [k, fmtN(v), M.r((100 * v) / total, 1) + "%"]), note: "임베딩과 출력층이 거의 절반 → 작은 모델일수록 어휘 크기의 영향이 큼" },
    { type: "bullets", title: "드롭아웃은 어디에 들어가나", bullets: ["① 임베딩 직후 `drop_emb`", "② 어텐션 가중치 (MHA 내부 `self.dropout`)", "③ 각 잔차 더하기 직전 `drop_shortcut` (블록마다 2곳)", "모두 같은 `drop_rate` 사용 (0.1)", "5장 GPT-2 사전 훈련 가중치를 미세 튜닝할 때는 0.0 으로 두는 경우가 많음"] },

    { type: "deriv", title: "GPTModel 전체 모양 추적 (batch=2, n=4)", lines: [
      { eq: "in_idx            [2, 4]", why: "정수 토큰 ID" },
      { eq: "tok_emb(in_idx)   [2, 4, 768]", why: "행 조회" },
      { eq: "+ pos_emb(arange) [4, 768] → [2, 4, 768]", why: "브로드캐스팅" },
      { eq: "trf_blocks × 12   [2, 4, 768]", why: "모양 유지" },
      { eq: "final_norm        [2, 4, 768]", why: "마지막 정규화" },
      { eq: "out_head          [2, 4, 50257]", why: "토큰마다 어휘 점수" }] },
    { type: "grid", title: "블록을 지날 때 활성화 크기 변화 (개념 예시)", lead: "잔차 덕분에 블록을 지나도 값의 크기가 폭주하지 않고 조금씩만 변합니다 (LayerNorm 은 각 블록 입력을 정규화).", data: [["입력", 1.00, 1.00], ["블록 1", 1.05, 3.2], ["블록 4", 1.21, 41], ["블록 8", 1.43, "폭주"], ["블록 12", 1.62, "폭주"]], colLabels: ["위치", "Pre-LN+잔차 (상대 크기)", "정규화 없음 (상대 크기)"],
      frames: [{ text: ["숫자는 경향을 보여 주는 설명용 예시", "직접 확인: 각 블록 출력의 x.std() 를 출력해 보세요 (과제 4-L)"] }] },
    { type: "exercise", id: "4-L", title: "블록별 활성화 관찰", q: ["GPTModel 의 forward 를 복사해 각 블록 출력 뒤에 `print(i, x.std().item())` 를 넣고 무작위 입력으로 실행하세요.", "표준편차가 블록을 지날수록 어떻게 변하는지 그래프로 그리고 설명하세요."], hint: ["for i, blk in enumerate(self.trf_blocks)"],
      answer: "잔차 연결로 매 블록 출력에 입력이 더해지므로 표준편차가 천천히 증가하는 경향. 폭주하지 않는 이유는 각 블록 내부 입력이 LayerNorm 으로 정규화되어 F(x) 의 크기가 제한되기 때문. 값은 시드에 따라 다름." },

    { type: "flow", title: "Dropout 이 훈련과 추론에서 다른 이유", nodes: [{ t: "model.train()", sub: "p=0.1 무작위로 0" }, { t: "남은 값 ×1/(1−p)", sub: "기댓값 유지" }, { t: "model.eval()", sub: "아무것도 안 함" }],
      frames: [{ hl: 1, text: ["훈련: 매 스텝 다른 뉴런이 꺼짐 → 특정 경로 의존 방지"] }, { hl: 2, text: ["추론: 모든 뉴런 사용, 결과가 결정적", "스케일 보정 덕분에 두 모드의 평균 크기가 같음"] }] },
    { type: "exercise", id: "4-I", title: "블록 수와 파라미터", q: ["n_layers 를 12 → 24 로 늘리면 전체 파라미터는 몇 개 늘어나나요? (d=768, qkv_bias=True)", "전체 대비 몇 % 증가인가요?"], hint: ["블록 하나 = MHA + FFN + LayerNorm×2"],
      answer: `블록 하나 ${fmtN(blockTotal)}개 × 12 = ${fmtN(blockTotal * 12)}개 증가, ${M.r((100 * blockTotal * 12) / total, 1)}% 증가` },
  ],
  "E:6": [

    { type: "formula", title: "출력층과 로짓", eqs: [{ eq: "logits = h · W_outᵀ", note: "h: 마지막 LayerNorm 출력 [b, n, 768]" }, { eq: "P(다음 토큰 = k) = softmax(logits)ₖ", note: "어휘 50,257개에 대한 확률" }],
      vars: [["h", "토큰 위치별 최종 은닉 벡터"], ["W_out", "출력층 가중치 [50257, 768]"], ["logits", "정규화 전 점수 [b, n, 50257]"], ["k", "어휘 안의 토큰 번호"]],
      bullets: ["모든 위치에서 '그 다음 토큰'의 확률을 동시에 계산", "훈련(5장)은 모든 위치의 예측을 한 번에 채점", "생성(4.7)은 마지막 위치만 사용"] },
    { type: "bullets", title: "모든 위치의 출력이 왜 필요한가", bullets: ["생성할 때는 마지막 위치 출력만 쓰지만", "훈련할 때는 n 개 위치 모두가 각자 다음 토큰을 예측 → 샘플 하나로 n 개 학습 신호", "코잘 마스크 덕분에 위치 i 의 예측은 i 이전 토큰만 보고 만들어짐", "그래서 한 번의 순전파로 '정답을 보지 않은' n 개 예측을 얻음", "이것이 트랜스포머 훈련이 RNN 보다 훨씬 빠른 핵심 이유 (병렬화)"] },
    { type: "exercise", id: "4-O", title: "위치별 예측 확인", q: ["무작위 GPTModel 에 'Every effort moves you' (4토큰) 를 넣고 출력 [1, 4, 50257] 의 각 위치에서 argmax 토큰을 디코드해 보세요.", "각 위치의 예측은 어떤 토큰들을 '보고' 만들어졌나요?"], hint: ["logits.argmax(dim=-1)"],
      answer: "위치 0 은 'Every' 만, 위치 1 은 'Every effort', 위치 2 는 앞 3개, 위치 3 은 4개 모두를 보고 다음 토큰을 예측합니다. 훈련 전이므로 디코드 결과는 무의미한 토큰입니다." },
    { type: "deriv", title: "로짓 → 다음 토큰 (작은 어휘 예)", lead: "어휘 5개 [the, cat, sat, on, mat], 마지막 위치 로짓 = [1.2, 3.1, 0.4, -0.5, 2.0]",
      lines: (() => { const z = [1.2, 3.1, 0.4, -0.5, 2.0], p = M.softmax(z), V = ["the", "cat", "sat", "on", "mat"]; return [
        { eq: `softmax(z) = ${M.fmt(p, 3)}`, why: "확률로 변환" },
        { eq: `argmax = ${p.indexOf(Math.max(...p))} → '${V[p.indexOf(Math.max(...p))]}'`, why: "가장 큰 확률" },
        { eq: `argmax(z) = ${z.indexOf(Math.max(...z))}`, why: "로짓에서 바로 골라도 같음 (softmax 는 단조 증가)" },
        { eq: `확률 합 = ${M.r(p.reduce((a, b) => a + b), 3)}`, why: "5장에서는 이 확률로 샘플링도 함" }]; })() },
    { type: "table", title: "생성 비용: 토큰 하나를 더 만들 때마다", head: ["항목", "이 장의 구현", "KV 캐시 사용 시"], colW: [3.5, 4.4, 4.4],
      rows: [["모델에 넣는 길이", "전체 문맥 n", "새 토큰 1개"], ["어텐션 계산", "O(n²) 전부 다시", "O(n) (새 행만)"], ["n 개 생성 총비용", "O(n³) 수준", "O(n²) 수준"], ["구현 복잡도", "단순", "캐시 관리 필요"]] },

    { type: "grid", title: "생성 중 확률 분포 들여다보기 (예시 로짓)", lead: "어휘 5개 예에서 단계마다 로짓이 바뀌고 argmax 가 고르는 토큰", data: [[1.2, 3.1, 0.4, -0.5, 2.0], [0.3, 0.1, 2.8, 1.0, 0.2], [0.5, -0.2, 0.1, 3.3, 0.4], [2.9, 0.2, 0.1, 0.3, 1.1], [0.2, 0.4, 0.3, 0.1, 3.0]].map((z) => M.softmax(z).map((p) => M.r(p, 2))), rowLabels: ["step1", "step2", "step3", "step4", "step5"], colLabels: ["the", "cat", "sat", "on", "mat"], fmt: 2,
      frames: [{ hl: [[0, 1]], text: ["step1: cat"] }, { hl: [[0, 1], [1, 2]], text: ["step2: sat"] }, { hl: [[0, 1], [1, 2], [2, 3], [3, 0], [4, 4]], text: ["… cat sat on the mat", "탐욕적 선택은 항상 최댓값 → 같은 입력엔 같은 출력", "5장에서 온도·top-k 로 다양성 추가"] }] },
    { type: "exercise", id: "4-M", title: "미니 프로젝트: 구조 비교 보고서", level: "과제", q: ["GPTModel 을 다음 세 가지로 변형해 파라미터 수와 무작위 입력 [1, 128] 의 순전파 시간을 비교하세요.", "① 기본 ② FFN 확장 비율 2배 ③ n_layers 6, emb_dim 1024, n_heads 16", "결과 표와 함께 '파라미터 수와 속도의 관계'를 3문장으로 쓰세요."], hint: ["time.perf_counter, torch.no_grad", "FeedForward 클래스에 비율 인자 추가"],
      answer: "평가: 파라미터 수가 식과 일치, 시간 측정 시 워밍업·반복 평균 사용, 설명에 '연산량은 대체로 파라미터 수와 토큰 수에 비례하나 어텐션 n² 항과 메모리 대역폭도 영향'을 언급하면 우수." },
    { type: "exercise", id: "4-J", title: "생성 결과 해석", q: ["훈련하지 않은 GPTModel 로 'Hello, I am' 을 6토큰 이어 생성했더니 의미 없는 단어가 나왔습니다.", "① 왜 그런가요? ② 같은 코드로 두 번 실행해 결과가 같으려면 무엇이 필요한가요?"], hint: ["가중치는 무작위 초기화", "eval, 시드"],
      answer: "① 가중치가 무작위라 로짓도 사실상 무작위 → 의미 없는 토큰. 5장 훈련이나 GPT-2 가중치 로드가 필요. ② model.eval() 로 드롭아웃을 끄고, 모델 생성 전에 torch.manual_seed 로 같은 초기 가중치를 만들면 탐욕적 생성은 결정적으로 같은 결과." },
  ],

  "E:1": [
    { type: "table", title: "GPT 계열 규모 비교", head: ["모델", "연도", "파라미터", "층", "d", "문맥"], colW: [2.6, 1.4, 2.4, 1.4, 1.8, 2.7],
      rows: [["GPT-1", "2018", "1.17억", "12", "768", "512"], ["GPT-2 small", "2019", "1.24억", "12", "768", "1,024"], ["GPT-2 XL", "2019", "15억", "48", "1,600", "1,024"], ["GPT-3", "2020", "1,750억", "96", "12,288", "2,048"]], note: "구조의 핵심(임베딩 → 블록 반복 → 출력층)은 같고 크기와 데이터만 커졌습니다." },
    { type: "exercise", id: "4-K", title: "설정 바꿔 보기", q: ["GPT_CONFIG_124M 에서 emb_dim 을 1024 로 바꾸고 n_heads 는 그대로 12 로 두면 어떤 문제가 생기나요?"], hint: ["head_dim = emb_dim / n_heads"],
      answer: "1024 / 12 는 정수가 아니므로 MultiHeadAttention 생성자의 assert d_out % num_heads == 0 에서 AssertionError. n_heads 를 16 (head_dim 64) 등 나누어떨어지는 값으로 바꿔야 함 — GPT-2 medium 구성." },
  ],
  "S:2": [
    { type: "bullets", title: "왜 정규화가 필요한가", bullets: ["층을 깊게 쌓으면 활성화 값의 크기가 층마다 커지거나 작아짐", "값이 폭주하면 기울기 폭주, 사라지면 기울기 소실 → 훈련 불안정", "정규화: 각 토큰 벡터를 **평균 0, 분산 1** 로 맞춘 뒤 학습 가능한 크기·이동(scale, shift)을 적용", "LayerNorm 은 배치와 무관하게 **토큰 하나의 특징 차원**에서 계산", "→ 배치 크기가 1이어도, 문장 길이가 달라도 똑같이 동작"], side: { title: "한 줄 식", text: ["y = scale · (x − μ) / √(σ² + ε) + shift"] } },
    { type: "deriv", title: "LayerNorm 손계산", lead: `토큰 벡터 x = [${x.join(", ")}]`,
      lines: [
        { eq: `μ = (${x.join(" + ")}) / 4 = ${M.r(mu, 4)}`, why: "특징 차원 평균" },
        { eq: `σ² = ${M.r(vr, 4)}`, why: `편차 제곱 평균: ${x.map((v) => M.r((v - mu) ** 2, 2)).join(", ")} 의 평균 (unbiased=False)` },
        { eq: `√(σ² + ε) = ${M.r(Math.sqrt(vr + eps), 4)}`, why: "ε=1e-5: 0으로 나누기 방지" },
        { eq: `x̂ = ${M.fmt(ln, 4)}`, why: "평균을 빼고 표준편차로 나눔" },
        { eq: `mean(x̂) = ${M.r(M.mean(ln), 4)}, var(x̂) = ${M.r(M.variance(ln), 4)}`, why: "확인: 평균 0, 분산 ≈ 1", say: "[강의 대본] 마지막에 scale=1, shift=0 으로 시작하므로 처음에는 x̂ 가 그대로 출력됩니다. 훈련하면서 필요한 크기로 조정됩니다." }] },
    { type: "cards", title: "LayerNorm 대 BatchNorm", cards: [
      { h: "BatchNorm", t: ["배치 안의 같은 특징끼리 평균·분산", "배치 크기에 의존, 추론용 이동 평균 필요", "CNN 이미지 모델에서 흔함"] },
      { h: "LayerNorm", t: ["토큰 하나의 모든 특징으로 평균·분산", "배치 크기와 무관", "트랜스포머·LLM 표준"] },
      { h: "RMSNorm (참고)", t: ["평균 빼기 없이 제곱 평균 제곱근으로만 나눔", "Llama 계열에서 사용", "계산 조금 더 단순"] }] },
    { type: "bullets", title: "unbiased=False 를 쓰는 이유", bullets: ["`x.var(unbiased=True)`: n−1 로 나눔 (표본 분산, 베셀 보정)", "`unbiased=False`: n 으로 나눔 (모집단 분산)", "d=768 처럼 차원이 크면 두 값의 차이는 무시할 수준", "GPT-2 원본 구현(텐서플로)이 n 으로 나누므로 가중치 호환을 위해 같게 맞춤", "`nn.LayerNorm` 도 n 으로 나눔"] },
    { type: "exercise", id: "4-A", title: "LayerNorm 직접 계산", q: ["x = [2, 4, 4, 4, 5, 5, 7, 9] 에 LayerNorm(scale=1, shift=0, ε 무시)을 적용한 결과를 구하세요.", "그리고 scale=2, shift=1 이면 결과는?"], hint: ["평균 5, 분산 4"],
      answer: "μ=5, σ²=4, σ=2 → x̂ = [-1.5, -0.5, -0.5, -0.5, 0, 0, 1, 2]. scale=2, shift=1 → [-2, 0, 0, 0, 1, 1, 3, 5]" },
  ],
  "S:3": [
    { type: "table", title: "GELU 와 ReLU 값 비교", lead: "GELU(x) ≈ 0.5x(1 + tanh[√(2/π)(x + 0.044715x³)])", head: ["x", "ReLU", "GELU", "차이"], colW: [2.5, 3.2, 3.2, 3.4],
      rows: [-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3].map((v) => [String(v), M.r(M.relu(v), 4).toFixed(4), M.r(M.gelu(v), 4).toFixed(4), M.r(M.gelu(v) - M.relu(v), 4).toFixed(4)]),
      note: "GELU 는 음수 입력에서도 작은 음수를 내고(약 -0.17 까지), 0 근처에서 부드럽게 꺾입니다." },

    { type: "grid", title: "활성화 함수 모양을 숫자로 그려 보기", lead: "x 를 −3 에서 3 까지 바꿀 때 출력 (소수 둘째 자리)", data: [[-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3], [-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3].map((v) => M.r(M.relu(v), 2)), [-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3].map((v) => M.r(M.gelu(v), 2))], rowLabels: ["x", "ReLU", "GELU"],
      frames: [{ hlRow: 1, text: ["ReLU: 0 에서 뾰족하게 꺾임", "음수는 모두 0"] }, { hlRow: 2, text: ["GELU: 0 근처가 둥글게 휘어짐", "x≈−0.75 에서 최솟값 약 −0.17", "x 가 크면 ReLU 와 거의 같음"] }] },
    { type: "bullets", title: "GELU 가 LLM 에서 선호되는 이유", bullets: ["모든 곳에서 미분 가능 → 기울기 흐름이 매끄러움", "음수 입력에 0이 아닌 작은 값 → '죽은 뉴런'(항상 0) 문제 완화", "확률적 해석: 입력을 정규분포 누적확률만큼 통과시키는 게이트", "계산은 ReLU 보다 조금 비싸지만 성능 향상이 더 큼", "최신 모델은 SwiGLU 등 게이트 변형을 많이 씀 (원리는 비슷)"] },
    { type: "flow", title: "피드포워드 네트워크: 넓혔다가 좁히기", nodes: [{ t: "입력", sub: "[b, n, 768]" }, { t: "Linear 768→3072", sub: "4배 확장" }, { t: "GELU", sub: "비선형" }, { t: "Linear 3072→768", sub: "원래 크기" }, { t: "출력", sub: "[b, n, 768]" }],
      frames: [{ hl: 1, text: ["토큰마다 **독립적으로** 적용 (토큰끼리 섞지 않음)", "섞는 일은 어텐션 담당"] }, { hl: 2, text: ["넓은 공간에서 비선형 변환 → 표현력 확보"] }, { hl: 4, text: ["입·출력 모양이 같아 잔차 연결 가능", "블록을 몇 번이든 쌓을 수 있는 이유"] }] },
    { type: "deriv", title: "FFN 파라미터 수 (d=768)", lines: [
      { eq: `Linear1: 768×3072 + 3072 = ${fmtN(768 * 3072 + 3072)}`, why: "가중치 + 편향" },
      { eq: `Linear2: 3072×768 + 768 = ${fmtN(3072 * 768 + 768)}`, why: "가중치 + 편향" },
      { eq: `FFN 합계 = ${fmtN(blk.ffn)}`, why: "블록 하나" },
      { eq: `MHA 합계 = ${fmtN(blk.attn)} (qkv_bias=True 기준)`, why: "3장에서 계산" },
      { eq: `FFN / MHA ≈ ${M.r(blk.ffn / blk.attn, 2)}배`, why: "블록 파라미터의 약 2/3 가 FFN", say: "[강의 대본] 많은 사람이 어텐션이 대부분이라 생각하지만 실제로는 FFN 이 두 배 큽니다." }] },
    { type: "exercise", id: "4-B", title: "확장 비율 바꾸기", q: ["FFN 의 확장 비율을 4배에서 2배, 8배로 바꾸면 블록 하나의 FFN 파라미터 수는? (d=768, 편향 포함)"], hint: ["d·k·d + k·d + k·d·d + d"],
      answer: [2, 8].map((k) => `${k}배: ${fmtN(768 * k * 768 * 2 + k * 768 + 768)}`).join(", ") + ` (4배: ${fmtN(blk.ffn)})` },
  ],
  "S:4": [
    { type: "deriv", title: "잔차 연결이 기울기를 살리는 이유", lead: "y = x + F(x) 일 때 역전파",
      lines: [
        { eq: "∂y/∂x = I + ∂F/∂x", why: "항등 경로 I 가 항상 더해짐" },
        { eq: "깊이 L 이면 ∂y_L/∂x_0 = Π (I + ∂Fᵢ/∂x)", why: "층마다 곱해짐" },
        { eq: "잔차 없음: Π ∂Fᵢ/∂x → 작은 값의 곱 → 0", why: "기울기 소실" },
        { eq: "잔차 있음: 전개하면 I 항이 남음", why: "최소한 기울기 1 의 고속도로", say: "[강의 대본] 실습 4-3 에서 잔차 유무에 따른 층별 기울기 크기를 숫자로 비교합니다." }] },
    { type: "table", title: "잔차 유무에 따른 기울기 크기 (슬라이드 4.4 예제 경향)", head: ["층", "잔차 없음", "잔차 있음"], colW: [3, 4.6, 4.7],
      rows: [["layers.0", "매우 작음 (≈1e-4 수준)", "≈0.2 수준"], ["layers.1", "작음", "≈0.1~0.2"], ["layers.2", "작음", "≈0.1~0.3"], ["layers.3", "조금 큼", "≈0.2~0.6"], ["layers.4", "가장 큼", "≈1 이상"]], note: "정확한 값은 시드와 버전에 따라 다릅니다. 슬라이드 코드 출력과 직접 비교하세요." },
    { type: "bullets", title: "Pre-LN 대 Post-LN", bullets: ["원 트랜스포머(2017): **Post-LN** — 잔차를 더한 뒤 LayerNorm", "GPT-2 이후: **Pre-LN** — LayerNorm 을 먼저, 잔차는 원래 x 에 더함", "Pre-LN 은 잔차 경로가 정규화를 거치지 않아 깊은 모델도 안정적으로 훈련", "이 장의 TransformerBlock 은 Pre-LN: `x = x + drop(att(norm1(x)))`", "마지막 블록 뒤에 별도 `final_norm` 이 필요한 이유"] },
  ],
  "S:5": [
    { type: "flow", title: "TransformerBlock.forward 한 줄씩", vertical: true, nodes: [{ t: "shortcut = x" }, { t: "x = norm1(x)" }, { t: "x = att(x)", sub: "MultiHeadAttention" }, { t: "x = drop_shortcut(x); x = x + shortcut" }, { t: "shortcut = x; x = norm2(x)" }, { t: "x = ff(x)", sub: "FeedForward" }, { t: "x = drop_shortcut(x); x = x + shortcut" }],
      frames: [{ hl: 2, h: "토큰끼리 정보 교환", text: ["어텐션은 문장 안 다른 토큰을 참고", "출력 모양 [b, n, 768] 유지"] }, { hl: 3, h: "첫 번째 잔차", text: ["드롭아웃 후 원래 입력을 더함"] }, { hl: 5, h: "토큰별 변환", text: ["FFN 은 토큰마다 독립"] }, { hl: 6, h: "두 번째 잔차", text: ["블록 출력 = 입력과 같은 모양 → 다음 블록 입력"] }] },
    { type: "table", title: "GPT-2 small 파라미터 전체 계산", head: ["구성", "식", "개수"], colW: [3.2, 5.6, 3.5],
      rows: [["토큰 임베딩", "50257 × 768", fmtN(C.vocab * C.d)], ["위치 임베딩", "1024 × 768", fmtN(C.ctx * C.d)], ["MHA × 12", "(3·768² + 3·768 + 768² + 768) × 12", fmtN(blk.attn * 12)], ["FFN × 12", "(2·768·3072 + 3072 + 768) × 12", fmtN(blk.ffn * 12)], ["LayerNorm × 24 + 1", "2·768 × 25", fmtN(2 * C.d * 25)], ["출력층", "768 × 50257 (편향 없음)", fmtN(C.vocab * C.d)], ["합계", "", fmtN(total)]],
      note: "qkv_bias=True 기준. 출력층을 토큰 임베딩과 공유(weight tying)하면 38,597,376 개가 빠져 약 1.24억 → 이름이 '124M'", notes: "[강의 대본] 슬라이드 코드의 total_params 출력과 비교합니다. qkv_bias=False 인 GPT_CONFIG_124M 으로 만들면 편향 3·768·12=27,648 개가 줄어듭니다." },
    { type: "deriv", title: "모델 메모리 크기 추정", lines: [
      { eq: `파라미터 ${fmtN(total)} 개`, why: "가중치 공유 없음" },
      { eq: "float32 = 4바이트", why: "기본 자료형" },
      { eq: `${fmtN(total)} × 4 ≈ ${M.r(total * 4 / 1024 ** 2, 1)} MB`, why: "가중치만" },
      { eq: "훈련 시: 가중치 + 기울기 + AdamW 상태 2개 ≈ 4배", why: `≈ ${M.r(total * 16 / 1024 ** 3, 2)} GB + 활성화 메모리`, say: "[강의 대본] 훈련은 추론보다 메모리가 몇 배 더 듭니다. 5장에서 GPU 메모리 부족을 만나면 이 계산을 떠올리게 합니다." }] },
    { type: "table", title: "GPT-2 크기별 구성과 파라미터 (가중치 공유 없음, qkv_bias=True)", head: ["모델", "emb_dim", "n_layers", "n_heads", "파라미터(계산)"], colW: [2.4, 2.2, 2.2, 2.2, 3.3],
      rows: Object.entries(sizes).map(([k, [d, L, h]]) => { const b = per(d); const t = C.vocab * d * 2 + C.ctx * d + L * (b.attn + b.ffn + b.ln) + 2 * d; return [k, String(d), String(L), String(h), fmtN(t)]; }), note: "연습 4.2 에서 이 값을 코드로 확인합니다." },
    { type: "exercise", id: "4-C", title: "가중치 공유 확인", q: ["`model.tok_emb.weight.shape` 와 `model.out_head.weight.shape` 를 출력해 비교하세요.", "공유하려면 어떤 코드 한 줄이면 되나요? 장단점은?"], hint: ["둘 다 [50257, 768]"],
      answer: "둘 다 torch.Size([50257, 768]). 공유: model.out_head.weight = model.tok_emb.weight. 장점: 파라미터 3,860만 개 절약, 메모리 감소. 단점: 입력과 출력 표현을 같은 행렬로 묶어 유연성이 줄 수 있음 — 이 과목은 훈련 안정성을 위해 공유하지 않지만 5장 GPT-2 가중치 로드 때는 공유된 원본 값을 두 곳에 복사합니다." },
  ],
  "S:6": [
    { type: "flow", title: "탐욕적 생성 한 단계", nodes: [{ t: "문맥 ID", sub: "[1, n]" }, { t: "모델 → 로짓", sub: "[1, n, 50257]" }, { t: "마지막 위치만", sub: "[1, 50257]" }, { t: "softmax → argmax", sub: "[1, 1]" }, { t: "문맥에 이어 붙이기", sub: "[1, n+1]" }],
      frames: [0, 2, 3, 4].map((i) => ({ hl: i, text: [{ 0: "처음에는 프롬프트 토큰들", 2: "다음 토큰 예측은 마지막 위치의 출력만 필요", 3: "가장 확률이 높은 토큰 하나 선택 (softmax 는 순위를 바꾸지 않아 생략 가능)", 4: "max_new_tokens 번 반복. 문맥이 context_length 를 넘으면 앞을 잘라냄" }[i]] })) },
    { type: "grid", title: "생성 루프 진행 모습 (예시 토큰)", lead: "프롬프트 'Hello, I am' (4토큰) 에서 6토큰 생성. 훈련 전 모델이라 무작위 토큰이 나옵니다.", data: [0, 1, 2, 3, 4, 5].map((k) => ["15496", "11", "314", "716", ...["27018", "24086", "47843", "30961", "42348", "7267"].map((t, j) => (j <= k ? t : "·"))]), rowLabels: ["step 1", "step 2", "step 3", "step 4", "step 5", "step 6"], colLabels: ["Hello", ",", " I", " am", "new1", "new2", "new3", "new4", "new5", "new6"],
      frames: [{ hl: [[0, 4]], text: ["매 단계 전체 문맥을 다시 모델에 넣음", "ID 값은 실행마다 달라질 수 있는 예시"] }, { hl: [[5, 9]], text: ["훈련 전이라 의미 없는 문장", "5장에서 훈련 후 같은 루프로 의미 있는 문장 생성"] }] },
    { type: "bullets", title: "model.eval() 과 torch.no_grad()", bullets: ["`model.eval()`: 드롭아웃 끔 → 같은 입력에 같은 출력", "`torch.no_grad()`: 계산 그래프를 만들지 않음 → 메모리·속도 절약", "생성·평가 때는 둘 다 사용, 훈련 루프로 돌아가면 `model.train()`", "eval 을 빠뜨리면 생성 결과가 실행마다 달라짐 (드롭아웃 무작위성)", "5장의 `evaluate_model` 이 이 패턴을 그대로 사용"] },
    { type: "exercise", id: "4-D", title: "context_size 잘라내기", q: ["`generate_text_simple(model, idx, max_new_tokens=5, context_size=4)` 에 길이 6 인 idx 를 넣으면 첫 단계에서 모델에 들어가는 토큰은 무엇인가요?", "이 잘라내기가 없으면 어떤 오류가 날 수 있나요?"], hint: ["idx[:, -context_size:]"],
      answer: "마지막 4개 토큰만 입력됩니다. 잘라내지 않으면 문맥이 context_length 를 넘을 때 위치 임베딩 조회에서 IndexError, 그리고 어텐션 마스크 버퍼 크기 초과 오류가 납니다." },
  ],
  end: [
    { type: "table", title: "4장 구성 요소와 역할", head: ["구성 요소", "역할", "입·출력 모양", "파라미터(d=768)"], colW: [2.8, 4.2, 2.8, 2.5],
      rows: [["LayerNorm", "토큰 벡터 크기 안정화", "[b,n,d]→[b,n,d]", "1,536"], ["GELU", "부드러운 비선형", "모양 유지", "0"], ["FeedForward", "토큰별 표현 변환", "[b,n,d]→[b,n,d]", fmtN(blk.ffn)], ["MultiHeadAttention", "토큰 간 정보 교환", "[b,n,d]→[b,n,d]", fmtN(blk.attn)], ["TransformerBlock", "위 넷 + 잔차", "모양 유지", fmtN(blockTotal)], ["GPTModel", "임베딩 + 블록×12 + 출력층", "[b,n]→[b,n,V]", fmtN(total)]] },

    { type: "table", title: "4장에서 자주 하는 실수", head: ["증상", "원인", "해결"], colW: [3.4, 4.4, 4.5],
      rows: [["mat1 and mat2 shapes cannot be multiplied", "emb_dim 과 Linear 입력 크기 불일치", "설정값을 한 곳(cfg)에서만 읽기"], ["출력이 실행마다 다름", "model.eval() 누락", "생성 전 eval()"], ["파라미터 수가 다름", "qkv_bias 설정 차이", "cfg['qkv_bias'] 확인"], ["생성이 느림", "매 단계 전체 문맥 재계산", "정상 (KV 캐시 미사용)"], ["IndexError (위치 임베딩)", "context_length 초과", "idx[:, -context_size:]"]] },
    { type: "bullets", title: "print(model) 로 구조 확인하기", bullets: ["`print(model)` 은 모듈 계층을 들여쓰기로 보여 줌", "`(trf_blocks): Sequential( (0): TransformerBlock( (att): MultiHeadAttention …`", "`model.named_parameters()` 로 이름과 모양을 함께 출력", "5장에서 GPT-2 가중치를 넣을 때 이 이름표를 기준으로 매핑", "실습: 이름에 'att' 가 들어간 파라미터만 골라 개수 세기"] },
    { type: "exercise", id: "4-N", title: "이름으로 파라미터 세기", q: ["`model.named_parameters()` 를 이용해 ① 어텐션 관련 ② FFN 관련 ③ LayerNorm 관련 파라미터 수를 각각 구하는 코드를 쓰세요."], hint: ["이름에 'att', 'ff', 'norm' 포함 여부"],
      answer: "sum(p.numel() for n, p in model.named_parameters() if '.att.' in n) 처럼 이름으로 필터. 결과(qkv_bias=False): 어텐션 ≈ 28.3M, FFN ≈ 56.7M, LayerNorm 38,400 (25개 × 1,536)." },
    { type: "exercise", id: "4-E", title: "종합: 나만의 작은 GPT", level: "종합", q: ["emb_dim=256, n_layers=4, n_heads=4, context_length=256 인 GPT 를 만들고", "① 파라미터 수 ② float32 크기(MB) ③ 무작위 입력 [2, 256] 에 대한 출력 모양 ④ 124M 모델과 생성 속도 비교 를 보고하세요."], hint: ["vocab 은 50257 그대로", "time.perf_counter()"],
      answer: (() => { const d = 256, L = 4; const b = per(d); const t = C.vocab * d * 2 + 256 * d + L * (b.attn - 3 * d + b.ffn + b.ln) + 2 * d; return `qkv_bias=False 기준 약 ${fmtN(t)}개 (임베딩·출력층이 대부분), ≈ ${M.r(t * 4 / 1024 ** 2, 1)} MB, 출력 [2, 256, 50257]. 속도는 환경에 따라 다르나 수 배 빠름.`; })() },
  ],
};
