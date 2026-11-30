// 부록 E 확장: LoRA — 개념 해설, 손계산, 단계 그림, 연습문제 (강의용으로 새로 작성)
const M = require("./_math");
const fmtN = (n) => n.toLocaleString("en-US");
const lora = (din, dout, r) => r * (din + dout);
// GPT-2 small 의 Linear 층 (블록당): W_q, W_k, W_v, out_proj (768x768), ff1 (768x3072), ff2 (3072x768) + out_head (768x2)
const perBlock = (r) => 4 * lora(768, 768, r) + lora(768, 3072, r) + lora(3072, 768, r);
const totalLoRA = (r) => 12 * perBlock(r) + lora(768, 2, r);

module.exports = {
  start: [
    { type: "cards", title: "왜 파라미터 효율 미세 튜닝인가", cards: [
      { h: "전체 미세 튜닝", t: ["모든 가중치 업데이트", "과제마다 모델 전체 사본 저장", "메모리: 가중치 + 기울기 + 옵티마이저 상태"] },
      { h: "일부 층만 (6장)", t: ["마지막 블록만 학습", "간단하지만 표현 변경이 제한적"] },
      { h: "LoRA", t: ["원래 가중치는 얼리고 작은 행렬 두 개만 학습", "과제별로 작은 어댑터만 저장", "전체 미세 튜닝에 가까운 성능"] }] },
    { type: "table", title: "부록 E 의 위치", head: ["", "6장", "부록 E"], colW: [2.6, 4.8, 4.9],
      rows: [["과제", "스팸 분류", "같은 스팸 분류"], ["학습 대상", "마지막 블록 + LN + 헤드", "모든 Linear 의 LoRA + 헤드"], ["학습 파라미터", "7,090,946", `${fmtN(totalLoRA(16))} (r=16)`], ["결과", "정확도 95% 이상", "비슷한 수준"]] },
  ],
  "S:1": [
    { type: "formula", title: "LoRA 식", eqs: [{ eq: "W' = W + ΔW,  ΔW = s·A·B", note: "W 는 얼리고 A, B 만 학습" }, { eq: "x·W' = x·W + s·(x·A)·B", note: "s: 원 논문 α/r, 이 부록 구현은 α" }],
      vars: [["W", "원래 가중치 [d_in, d_out] (고정)"], ["A", "[d_in, r] (작은 무작위 값으로 시작)"], ["B", "[r, d_out] (0 으로 시작)"], ["r", "랭크 (예: 8, 16)"], ["α", "보정 크기 배율"]] },
    { type: "deriv", title: "파라미터 수 비교 (768×768 층 하나)", lines: [
      { eq: `전체 ΔW: 768 × 768 = ${fmtN(768 * 768)}`, why: "일반 미세 튜닝" },
      { eq: `LoRA r=8: 8 × (768 + 768) = ${fmtN(lora(768, 768, 8))}`, why: `${M.r((100 * lora(768, 768, 8)) / (768 * 768), 1)}%` },
      { eq: `LoRA r=16: ${fmtN(lora(768, 768, 16))}`, why: `${M.r((100 * lora(768, 768, 16)) / (768 * 768), 1)}%` },
      { eq: `LoRA r=64: ${fmtN(lora(768, 768, 64))}`, why: `${M.r((100 * lora(768, 768, 64)) / (768 * 768), 1)}%` }] },
    { type: "grid", title: "저랭크란? 작은 예로 보기", lead: "4×4 행렬을 4×1 과 1×4 의 곱(랭크 1)으로 표현", data: (() => { const a = [1, 2, 0, -1], b = [0.5, 1, 0, 2]; return a.map((x) => b.map((y) => M.r(x * y, 2))); })(), rowLabels: ["a=1", "a=2", "a=0", "a=−1"], colLabels: ["b=0.5", "b=1", "b=0", "b=2"],
      frames: [{ text: ["16개 값을 8개(4+4)로 표현", "모든 행이 서로 배수 관계 → 랭크 1", "LoRA 는 '업데이트 ΔW 는 이런 저랭크 구조로 충분하다'고 가정"] }] },
    { type: "bullets", title: "B 를 0 으로 시작하는 이유", bullets: ["훈련 시작 시 ΔW = A·B = 0 → 모델 출력이 원래 GPT-2 와 똑같음", "사전 훈련 성능에서 출발해 조금씩 보정", "A 도 0 이면 기울기가 흐르지 않음 → A 는 작은 무작위 값", "슬라이드 코드: `nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))`, `self.B = zeros`", "확인: LoRA 적용 직후 정확도가 6장 헤드 교체 직후와 같은지"] },
    { type: "exercise", id: "E-A", title: "LoRA 파라미터 손계산", q: ["d_in=768, d_out=3072 인 FFN 첫 Linear 에 r=16 LoRA 를 붙이면 학습 파라미터는 몇 개인가요? 원래 가중치 대비 비율은?"], hint: ["r × (d_in + d_out)"],
      answer: `16 × (768 + 3072) = ${fmtN(lora(768, 3072, 16))}개, 원래 ${fmtN(768 * 3072)} 대비 ${M.r((100 * lora(768, 3072, 16)) / (768 * 3072), 2)}%` },
  ],
  "S:2": [
    { type: "flow", title: "부록 E 준비 단계", nodes: [{ t: "6장 데이터·로더 재사용" }, { t: "GPT-2 124M 로드" }, { t: "분류 헤드 교체" }, { t: "LoRA 적용 전 정확도 확인" }],
      frames: [{ hl: 0, text: ["train/validation/test.csv 그대로", "max_length 120, batch 8"] }, { hl: 3, text: ["헤드가 무작위라 약 50% 근처", "LoRA 훈련 후와 비교할 기준선"] }] },
    { type: "exercise", id: "E-B", title: "기준선 기록", q: ["LoRA 적용 전 훈련·검증·테스트 정확도를 기록하고, 6장 헤드 교체 직후 값과 비교하세요. 같아야 하는 이유는?"], hint: ["B=0"],
      answer: "LoRA 를 붙여도 B=0 이라 출력이 바뀌지 않으므로, 같은 시드·같은 헤드 초기화라면 6장 헤드 교체 직후와 같은 정확도가 나옵니다(약 46~48%)." },
  ],
  "S:3": [
    { type: "flow", title: "LinearWithLoRA 의 순전파", nodes: [{ t: "x" }, { t: "self.linear(x)", sub: "원래 W (고정)" }, { t: "self.lora(x)", sub: "α·(x·A)·B" }, { t: "더하기" }],
      frames: [{ hl: 1, text: ["사전 훈련 가중치의 출력 그대로"] }, { hl: 2, text: ["작은 보정 항", "r 차원을 거쳐 가므로 계산도 적음"] }, { hl: 3, text: ["두 경로의 합이 최종 출력"] }] },
    { type: "deriv", title: "GPT-2 small 전체 LoRA 파라미터 (r=16)", lines: [
      { eq: `어텐션 4개 × 16×(768+768) = ${fmtN(4 * lora(768, 768, 16))}`, why: "W_q, W_k, W_v, out_proj" },
      { eq: `FFN 2개: 16×(768+3072)×2 = ${fmtN(2 * lora(768, 3072, 16))}`, why: "" },
      { eq: `블록 하나 = ${fmtN(perBlock(16))}`, why: "" },
      { eq: `× 12 블록 + 헤드 16×(768+2) = ${fmtN(totalLoRA(16))}`, why: "슬라이드 코드 출력과 비교" }] },
    { type: "table", title: "랭크 r 에 따른 학습 파라미터", head: ["r", "LoRA 파라미터", "전체(1.24억) 대비"], colW: [2, 5, 5.3],
      rows: [1, 4, 8, 16, 32, 64].map((r) => [String(r), fmtN(totalLoRA(r)), M.r((100 * totalLoRA(r)) / 124441346, 2) + "%"]), note: "r 을 2배로 하면 파라미터도 2배. 성능은 어느 정도 이상에서 포화되는 경우가 많음." },
    { type: "bullets", title: "α 와 r 의 관계", bullets: ["원 논문·PEFT 라이브러리: 보정 = (α / r) × (x·A·B)", "이 부록 구현: 보정 = α × (x·A·B) → r 을 바꿔도 α 로 직접 크기 조절", "라이브러리 설정을 옮겨 올 때 이 차이를 꼭 확인", "이 부록: r=16, α=16", "α 가 너무 크면 사전 훈련 지식이 크게 흔들림 (실습 E-2)"] },
    { type: "bullets", title: "학습 후 가중치 합치기 (merge)", bullets: ["추론 때 W' = W + α·A·B (이 구현 기준) 를 한 번 계산해 저장", "그러면 LoRA 경로 없이 일반 Linear 하나 → 추가 지연 없음", "과제마다 A, B 만 따로 저장해 두고 필요할 때 합칠 수도 있음", "여러 과제 어댑터를 하나의 기반 모델에 바꿔 끼우는 방식이 가능", "실습: merge 후 출력이 같은지 torch.allclose 로 확인"] },
    { type: "exercise", id: "E-C", title: "merge 구현", q: ["LinearWithLoRA 객체 layer 에서 합친 가중치를 만드는 코드를 쓰세요. nn.Linear.weight 가 [out, in] 이라는 점에 주의하세요."], hint: ["A@B 는 [in, out]"],
      answer: "delta = layer.lora.alpha * (layer.lora.A @ layer.lora.B); merged = layer.linear.weight.data + delta.T; new = nn.Linear(in, out); new.weight.data = merged; new.bias.data = layer.linear.bias.data. 확인: torch.allclose(new(x), layer(x))" },
    { type: "exercise", id: "E-D", title: "랭크 실험", q: ["r = 4, 16, 64 로 LoRA 미세 튜닝해 학습 파라미터 수, 훈련 시간, 테스트 정확도를 비교하세요."], hint: ["α 는 r 과 같게"],
      answer: "평가: 표 정리, r 이 커질수록 파라미터·시간 증가, 정확도는 작은 r 에서도 비슷하게 높을 수 있음(이 과제는 쉬움)을 관찰·설명." },
  ],

  "A:E.4 LoRALayer와 LinearWithLoRA": [
    { type: "deriv", title: "LoRALayer 코드 한 줄씩", lines: [
      { eq: "self.A = nn.Parameter(torch.empty(in_dim, rank))", why: "[in, r] 학습 파라미터" },
      { eq: "nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))", why: "nn.Linear 와 같은 방식의 무작위 초기화" },
      { eq: "self.B = nn.Parameter(torch.zeros(rank, out_dim))", why: "0 으로 시작 → 초기 ΔW = 0" },
      { eq: "self.alpha = alpha", why: "보정 크기 배율" },
      { eq: "forward: return self.alpha * (x @ self.A @ self.B)", why: "[.., in] → [.., r] → [.., out]", say: "[강의 대본] 원 논문은 α/r 로 나누지만 이 구현은 α 만 곱합니다. r 을 바꿀 때 α 조정에 주의하라고 덧붙입니다." }] },
    { type: "flow", title: "replace_linear_with_lora 의 재귀", vertical: true, nodes: [{ t: "for name, module in model.named_children():" }, { t: "  if isinstance(module, nn.Linear):" }, { t: "    setattr(model, name, LinearWithLoRA(module, rank, alpha))" }, { t: "  else: replace_linear_with_lora(module, rank, alpha)" }],
      frames: [{ hl: 2, h: "교체", text: ["원래 Linear 를 감싸는 새 모듈로 바꿔 끼움", "원래 가중치는 그대로 안에 보관"] }, { hl: 3, h: "재귀", text: ["블록 → 어텐션 → Linear 처럼 중첩된 모든 층을 찾아감"] }] },
  ],
  "A:E.4 LoRA 미세 튜닝 실행": [
    { type: "table", title: "LoRA 훈련 설정과 결과 기록", head: ["항목", "값", "내 결과"], colW: [3.4, 4.4, 4.5],
      rows: [["rank / alpha", "16 / 16", ""], ["학습률", "5e-5", ""], ["에포크", "5", ""], ["학습 파라미터", fmtN(totalLoRA(16)), ""], ["훈련 시간", "6장과 비슷하거나 약간 김", ""], ["테스트 정확도", "6장과 비슷한 수준", ""]] },
  ],
  "E:1": [
    { type: "table", title: "파라미터 효율 미세 튜닝(PEFT) 방법 비교", head: ["방법", "아이디어", "추가 파라미터"], colW: [2.8, 6, 3.5],
      rows: [["어댑터", "블록 사이에 작은 MLP 삽입", "작음, 추론 지연 있음"], ["프리픽스 튜닝", "학습 가능한 가상 토큰을 앞에 붙임", "매우 작음"], ["LoRA", "가중치 업데이트를 저랭크로", "작음, merge 하면 지연 없음"], ["QLoRA", "기반 모델은 4비트, LoRA 는 고정밀", "메모리 크게 절약"]] },
    { type: "deriv", title: "메모리 비교 어림 (GPT-2 small, float32)", lines: [
      { eq: "가중치 ≈ 0.5 GB", why: "두 방식 공통" },
      { eq: "전체 미세 튜닝: 기울기 0.5 + AdamW 1.0 GB", why: "≈ 2 GB" },
      { eq: `LoRA: 학습 파라미터 ${fmtN(totalLoRA(16))} → 기울기·상태 ≈ ${M.r(totalLoRA(16) * 12 / 1024 ** 2, 1)} MB`, why: "≈ 0.53 GB" },
      { eq: "큰 모델일수록 차이가 극적", why: "70억 모델 전체 튜닝 ≈ 100GB 이상" }] },
    { type: "exercise", id: "E-F", title: "어디에 LoRA 를 붙일까", q: ["어텐션의 W_q, W_v 에만 LoRA 를 붙이는 경우와 모든 Linear 에 붙이는 경우의 학습 파라미터 수를 비교하세요 (r=16, 헤드 제외)."], hint: ["블록당 2개 vs 6개"],
      answer: `W_q, W_v 만: 12 × 2 × ${fmtN(lora(768, 768, 16))} = ${fmtN(12 * 2 * lora(768, 768, 16))}. 모든 Linear: ${fmtN(12 * perBlock(16))}. 원 논문은 q, v 만으로도 좋은 결과를 보고했고, 최근에는 모든 Linear 에 붙이는 경우도 많음.` },

    { type: "grid", title: "저랭크 근사가 얼마나 정확한가 (계산 예)", lead: "4×4 행렬 D 와 랭크 1 근사 (거듭제곱법으로 계산)", data: (() => { const D = [[2.0, 1.0, 0.5, 0.2], [1.8, 1.1, 0.4, 0.3], [0.9, 0.5, 0.3, 0.1], [2.2, 1.2, 0.6, 0.1]]; let v = [1, 1, 1, 1]; for (let k = 0; k < 50; k++) { const u = D.map((r) => M.dot(r, v)); const w = [0, 1, 2, 3].map((j) => D.reduce((s, r, i) => s + r[j] * u[i], 0)); const n = Math.hypot(...w); v = w.map((x) => x / n); } const u = D.map((r) => M.dot(r, v)); const A1 = u.map((ui) => v.map((vj) => ui * vj)); return D.map((r, i) => [...r, "|", ...A1[i].map((x) => M.r(x, 2))]); })(), colLabels: ["D0", "D1", "D2", "D3", "", "근사0", "근사1", "근사2", "근사3"], fmt: 2,
      frames: [{ text: ["왼쪽 원래 값 16개, 오른쪽은 벡터 2개(4+4=8개 값)로 만든 근사", "값이 대체로 비슷 → 이런 행렬은 저랭크로 잘 표현됨", "LoRA 는 '미세 튜닝 중 가중치 변화 ΔW 가 이런 성질을 가진다'는 관찰에 기반"] }] },
    { type: "exercise", id: "E-J", title: "SVD 로 저랭크 근사 확인", q: ["torch.linalg.svd 로 무작위 768×768 행렬과 '랭크 8 행렬 + 작은 잡음' 행렬의 특이값을 비교하고, 상위 8개 특이값만으로 복원했을 때 상대 오차를 각각 구하세요."], hint: ["U, S, Vh = torch.linalg.svd(W); W8 = U[:, :8] @ torch.diag(S[:8]) @ Vh[:8]"],
      answer: "무작위 행렬은 특이값이 고르게 퍼져 랭크 8 근사 오차가 큼(대부분 정보 손실). 랭크 8 + 잡음 행렬은 상위 8개 특이값이 압도적이라 오차가 작음. LoRA 는 ΔW 가 후자에 가깝다는 가정." },

    { type: "deriv", title: "LoRA 계산량은 얼마나 늘어나나", lead: "토큰 하나, 768×768 층, r=16",
      lines: [
        { eq: "원래: x·W → 768×768 ≈ 59만 곱셈", why: "기존 연산" },
        { eq: "LoRA: x·A → 768×16 ≈ 1.2만", why: "압축" },
        { eq: "      (xA)·B → 16×768 ≈ 1.2만", why: "복원" },
        { eq: "추가 ≈ 4% (훈련·병합 전 추론)", why: "병합하면 0%" }] },
    { type: "table", title: "전체 미세 튜닝 vs LoRA 선택 기준", head: ["상황", "추천"], colW: [7, 5.3],
      rows: [["GPU 메모리가 넉넉하고 과제가 하나", "전체 미세 튜닝도 가능"], ["메모리가 부족", "LoRA / QLoRA"], ["과제가 여러 개", "LoRA 어댑터 여러 개"], ["기반 모델과 아주 다른 영역(새 언어)", "전체 또는 추가 사전 훈련 고려"], ["빠른 실험 반복", "LoRA (저장·훈련 빠름)"]] },

    { type: "flow", title: "LoRA 가 붙는 위치 (트랜스포머 블록 한 개)", vertical: true, nodes: [{ t: "LayerNorm 1" }, { t: "W_query · W_key · W_value  ← LoRA", sub: "768→768 ×3" }, { t: "out_proj  ← LoRA", sub: "768→768" }, { t: "LayerNorm 2" }, { t: "FFN Linear 1  ← LoRA", sub: "768→3072" }, { t: "FFN Linear 2  ← LoRA", sub: "3072→768" }],
      frames: [{ hls: [1, 2, 4, 5], h: "6곳", text: ["블록마다 Linear 6개 모두 교체 (이 부록 기본)", "LayerNorm·임베딩은 그대로 동결"] }, { hls: [1], h: "q, v 만 쓰는 경우", text: ["원 논문 실험에서 흔한 선택", "학습 파라미터가 더 적음"] }] },

    { type: "grid", title: "랭크에 따른 파라미터 비율 (768×768 층 하나)", data: [1, 2, 4, 8, 16, 32, 64, 128].map((r) => [r, lora(768, 768, r), M.r((100 * lora(768, 768, r)) / (768 * 768), 2)]), colLabels: ["r", "LoRA 파라미터", "원래 대비 %"],
      frames: [{ hlRow: 4, text: ["r=16: 약 4%"] }, { hlRow: 7, text: ["r=128 이면 33% → 저랭크의 이점이 줄어듦", "보통 r ≤ 64 범위에서 선택"] }] },
    { type: "exercise", id: "E-Q", title: "손익분기 랭크", q: ["768×768 층에서 LoRA 파라미터 수가 원래 행렬 크기와 같아지는 r 은? 이보다 크면 왜 의미가 없나요?"], hint: ["r × 1536 = 589,824"],
      answer: "r = 384. 이때 LoRA 가 전체 행렬만큼 파라미터를 써서 효율 이점이 사라지고, 오히려 원래 행렬을 직접 학습하는 편이 단순함." },
  ],
  "E:2": [
    { type: "bullets", title: "부록 E 를 시작하기 전 확인", bullets: ["6장 CSV 파일(train/validation/test)이 작업 폴더에 있는지", "GPT-2 124M 가중치(gpt2/124M) 재사용 가능", "LLVM 충돌 방지: `import torch._dynamo` 를 텐서플로보다 먼저", "CPU 로 5 에포크 수 분~십여 분", "결과 비교를 위해 6장 정확도 기록을 준비"] },

    { type: "table", title: "LoRA 용 데이터 준비 체크리스트", head: ["항목", "확인"], colW: [8.3, 4],
      rows: [["훈련·검증·테스트 분리, 중복 제거", "☐"], ["프롬프트 형식 통일 (훈련 = 추론)", "☐"], ["최대 길이 결정 (토큰 분포 확인)", "☐"], ["레이블·응답 품질 검수 (표본 50개 이상)", "☐"], ["민감 정보 제거", "☐"], ["기반 모델 성능을 먼저 측정 (비교 기준)", "☐"]] },
    { type: "deriv", title: "LoRA 훈련 중 무슨 일이 일어나나", lines: [
      { eq: "step 0: B = 0 → ΔW = 0", why: "출력은 원래 모델과 동일" },
      { eq: "∂L/∂B = (x·A)ᵀ · ∂L/∂out ≠ 0", why: "A 가 무작위라 B 에 기울기가 흐름" },
      { eq: "∂L/∂A = xᵀ · ∂L/∂out · Bᵀ = 0 (처음에만)", why: "B=0 이라 첫 스텝엔 A 의 기울기 0" },
      { eq: "B 가 조금 커지면 A 도 학습 시작", why: "둘이 함께 자라며 ΔW 형성", say: "[강의 대본] 처음 몇 스텝은 B 만 움직이고, 그다음부터 A 와 B 가 같이 학습됩니다. 그래서 B 를 0, A 를 무작위로 두는 조합이 중요합니다." }] },
    { type: "exercise", id: "E-K", title: "기울기 흐름 확인", q: ["LoRA 적용 직후 배치 하나로 loss.backward() 를 한 뒤 첫 LoRA 층의 A.grad 와 B.grad 의 노름을 출력하세요. 어느 쪽이 0 인가요? optimizer.step() 한 번 후 다시 확인하면?"], hint: ["model.trf_blocks[0].att.W_query.lora.A.grad"],
      answer: "첫 backward: A.grad 노름 0 (B=0 이라), B.grad 노름 > 0. 한 스텝 후 B 가 0 이 아니게 되면 다음 backward 에서 A.grad 도 0 이 아님." },

    { type: "flow", title: "6장 코드를 LoRA 로 바꾸는 차이", vertical: true, nodes: [{ t: "6장: 전체 동결 후 마지막 블록·LN 해제" }, { t: "부록 E: 전체 동결 유지" }, { t: "헤드 교체 (공통)" }, { t: "replace_linear_with_lora(model, 16, 16)" }, { t: "훈련 함수·평가 함수는 6장 것 그대로" }],
      frames: [{ hl: 1, h: "동결", text: ["사전 훈련 가중치는 한 개도 학습하지 않음"] }, { hl: 4, h: "재사용", text: ["train_classifier_simple, calc_accuracy_loader 그대로", "코드 변경이 작다는 것이 LoRA 의 실용적 장점"] }] },

    { type: "table", title: "부록 E 실행 시간 감각", head: ["환경", "5 에포크 예상"], colW: [6, 6.3],
      rows: [["노트북 CPU", "10분 안팎 (6장과 비슷하거나 약간 김)"], ["Colab T4", "1~2분"], ["Apple mps", "수 분"]], note: "LoRA 는 학습 파라미터가 적어도 순전파는 전체 모델을 지나므로 시간이 크게 줄지는 않습니다. 메모리 절약이 주 이점." },

    { type: "grid", wide: true, title: "6장 결과를 기준선으로 쓰기", data: [["지표", "6장 (마지막 블록)", "부록 E (LoRA)"], ["학습 파라미터", "7,090,946", "2,666,528"], ["훈련 정확도", "", ""], ["검증 정확도", "", ""], ["테스트 정확도", "", ""], ["훈련 시간", "", ""]], fs: 14,
      frames: [{ hlRow: 1, text: ["LoRA 는 약 38% 의 파라미터만 학습"] }, { hlRow: 4, text: ["직접 채워 비교 — 보통 비슷한 수준이 나옴"] }] },

    { type: "flow", title: "부록 E 실습 순서 한눈에", nodes: [{ t: "데이터 로더 (6장)" }, { t: "GPT-2 로드·헤드 교체" }, { t: "기준 정확도" }, { t: "LoRA 교체·동결 확인" }, { t: "훈련·평가" }],
      frames: [0, 2, 3, 4].map((i) => ({ hl: i, text: [{ 0: "CSV 3개와 SpamDataset 재사용", 2: "약 50% (무작위 헤드)", 3: "학습 파라미터 2,666,528 확인", 4: "5 에포크 후 6장과 비교" }[i]] })) },
  ],

  "E:3": [
    { type: "grid", title: "LoRA 출력 손계산 (작은 예)", lead: "x = [1, 2], W(2×2 고정) = [[1, 0], [0, 1]], A = [[0.1], [0.2]], B = [[0.5, −0.5]], α = 2", data: [["x·W", "[1, 2]", "원래 출력"], ["x·A", "[0.5]", "1×0.1 + 2×0.2"], ["(x·A)·B", "[0.25, −0.25]", "r=1 경로"], ["α × 보정", "[0.5, −0.5]", "이 구현 방식"], ["최종", "[1.5, 1.5]", "원래 + 보정"]], colLabels: ["계산", "값", "설명"], wide: true, fs: 14,
      frames: [{ hlRow: 1, text: ["입력을 r 차원(여기서는 1)으로 압축"] }, { hlRow: 4, text: ["W 는 그대로인데 출력이 바뀜 → A, B 만 학습해도 모델 동작을 조정 가능"] }] },
    { type: "deriv", title: "양자화 한 걸음: 4비트로 저장하면 (QLoRA 개념)", lead: "가중치 [-0.8, -0.1, 0.3, 0.9] 를 균등 간격 16단계로 근사",
      lines: (() => { const w = [-0.8, -0.1, 0.3, 0.9]; const mx = Math.max(...w.map(Math.abs)); const sc = mx / 7; const q = w.map((v) => Math.round(v / sc)); return [
        { eq: `스케일 = max|w| / 7 = ${M.r(sc, 4)}`, why: "부호 포함 4비트: −8~7" },
        { eq: `정수 = round(w / 스케일) = [${q.join(", ")}]`, why: "정수 4비트로 저장" },
        { eq: `복원 = 정수 × 스케일 = [${q.map((x) => M.r(x * sc, 3)).join(", ")}]`, why: "약간의 오차" },
        { eq: "메모리 1/8 (float32 대비)", why: "기반 모델은 이렇게 저장, LoRA 만 고정밀로 학습" }]; })() },
    { type: "bullets", title: "실무 LoRA 도구", bullets: ["Hugging Face PEFT 라이브러리: `LoraConfig(r, lora_alpha, target_modules)`", "target_modules 로 붙일 층 이름 지정 (예: q_proj, v_proj)", "bitsandbytes 로 4비트 양자화 + LoRA = QLoRA", "어댑터만 저장·공유 (수 MB~수백 MB)", "이 부록의 직접 구현을 이해하면 라이브러리 설정의 의미가 보임"] },
    { type: "exercise", id: "E-G", title: "LoRA 만 저장하기", q: ["모델 state_dict 에서 LoRA 파라미터(A, B)와 분류 헤드만 골라 저장하는 코드를 작성하고, 파일 크기를 전체 모델 저장과 비교하세요."], hint: ["이름에 'lora' 또는 'out_head' 포함"],
      answer: "sd = {k: v for k, v in model.state_dict().items() if 'lora' in k or 'out_head' in k}; torch.save(sd, 'lora_adapter.pth'). 크기 ≈ 2.67M × 4바이트 ≈ 10MB vs 전체 ≈ 500MB." },
    { type: "exercise", id: "E-H", title: "개념 확인", q: ["다음 중 옳은 것을 모두 고르세요.", "① LoRA 는 원래 가중치를 업데이트한다 ② B 를 0 으로 시작하면 초기 출력이 원래 모델과 같다 ③ r 이 클수록 학습 파라미터가 많다 ④ merge 후에는 추론 속도가 느려진다"], hint: ["merge 의 목적"],
      answer: "② ③ 이 옳음. ① 원래 가중치는 고정 ④ merge 하면 일반 Linear 하나라 추가 지연이 없음." },

    { type: "flow", title: "실무 LoRA 프로젝트 전체 흐름", nodes: [{ t: "기반 모델 선택" }, { t: "데이터 준비" }, { t: "LoRA 설정" }, { t: "훈련·평가" }, { t: "병합·배포" }],
      frames: [0, 1, 2, 3, 4].map((i) => ({ hl: i, text: [["과제 언어·크기·라이선스 확인", "GPU 메모리에 맞는 크기 (양자화 고려)"], ["지시·응답 형식 통일 (7장)", "훈련·검증·테스트 분리, 중복 제거"], ["r, α, 대상 층, 드롭아웃, 학습률", "작게 시작해 키우기"], ["손실 곡선 + 과제 지표 + 사람 평가", "기반 모델과 비교"], ["어댑터만 저장하거나 병합한 모델 저장", "추론 서버에 올리기"]][i] })) },
    { type: "table", title: "LoRA 하이퍼파라미터 출발점", head: ["항목", "흔한 시작값", "조정 방향"], colW: [3, 3.4, 5.9],
      rows: [["r", "8 또는 16", "성능 부족 시 32·64로"], ["α", "r 의 1~2배 (α/r 방식)", "너무 크면 불안정"], ["LoRA 드롭아웃", "0.05~0.1", "데이터가 적으면 높게"], ["대상 층", "어텐션 q, v (또는 모든 Linear)", "성능 부족 시 확대"], ["학습률", "1e-4 ~ 2e-4", "전체 미세 튜닝보다 크게"], ["에포크", "1~3", "검증 손실 보고 조기 종료"]], note: "라이브러리(α/r 스케일)를 기준으로 한 일반적인 출발점입니다. 이 부록 구현(α 만 곱함)과 스케일이 다르니 주의하세요." },
    { type: "grid", wide: true, title: "PEFT 라이브러리 설정 읽기 (개념 예)", data: [["LoraConfig(", ""], ["  r=16,", "랭크"], ["  lora_alpha=32,", "스케일 α (실제 배율은 α/r = 2)"], ["  target_modules=['q_proj', 'v_proj'],", "LoRA 를 붙일 층 이름"], ["  lora_dropout=0.05,", "LoRA 경로의 드롭아웃"], ["  task_type='CAUSAL_LM')", "다음 토큰 예측 모델"]], colLabels: ["설정", "의미"], fs: 13,
      frames: [{ hlRow: 3, text: ["층 이름은 모델마다 다름 (GPT-2: c_attn, Llama: q_proj 등)", "print(model) 로 이름 확인 후 지정"] }, { hlRow: 2, text: ["이 부록 구현의 α=16, r=16 은 라이브러리 기준 α/r=1 이 아니라 배율 16 에 해당", "설정을 옮길 때 스케일 차이를 맞춰야 함"] }] },
    { type: "deriv", title: "7B 모델 QLoRA 메모리 어림", lines: [
      { eq: "가중치 70억 × 0.5바이트(4비트) ≈ 3.5 GB", why: "기반 모델 양자화" },
      { eq: "LoRA r=16 (어텐션 4개 층) ≈ 수천만 개", why: "학습 파라미터" },
      { eq: "LoRA 기울기·옵티마이저 상태 ≈ 수백 MB", why: "16비트·32비트 혼합" },
      { eq: "활성화 메모리 (배치·길이에 비례)", why: "가장 크게 변하는 항목" },
      { eq: "합계 ≈ 10~16 GB → 단일 GPU 로 가능", why: "전체 미세 튜닝은 100GB 이상", say: "[강의 대본] 정확한 값은 모델 구조와 설정에 따라 다른 어림입니다. 핵심은 '가중치를 4비트로, 학습은 작은 LoRA 만'이라는 구조입니다." }] },
    { type: "cards", title: "여러 과제에 어댑터 바꿔 끼우기", cards: [
      { h: "기반 모델 하나", t: ["메모리에 한 번만 올림"] },
      { h: "과제별 어댑터", t: ["스팸 분류용, 요약용, 고객 응대용", "각각 수 MB~수백 MB"] },
      { h: "요청마다 선택", t: ["요청 종류에 맞는 어댑터를 적용", "서비스 운영 비용 절감"] }] },
    { type: "table", title: "LoRA 변형 기법 한눈에", head: ["기법", "아이디어"], colW: [3, 9.3],
      rows: [["QLoRA", "기반 모델 4비트 양자화 + LoRA"], ["DoRA", "가중치를 크기와 방향으로 나눠 방향 쪽을 LoRA 로 학습"], ["LoRA+", "A 와 B 에 다른 학습률"], ["AdaLoRA", "층마다 랭크를 자동 배분"]], note: "세부 내용은 각 논문을 참고하세요. 이 부록의 기본 LoRA 를 이해하면 변형도 읽을 수 있습니다." },
    { type: "exercise", id: "E-I", title: "7장 지시 튜닝에 LoRA 적용 실험", level: "과제", q: ["7장 코드를 LoRA(r=16, α=16, 모든 Linear)로 바꿔 1 에포크 훈련하고 전체 미세 튜닝 결과와 ① 학습 파라미터 ② 훈련 시간 ③ 메모리 ④ 테스트 응답 5개 를 비교하세요."], hint: ["모든 파라미터 requires_grad=False 후 replace_linear_with_lora", "옵티마이저에는 requires_grad 인 파라미터만"],
      answer: "평가: 학습 파라미터가 수백만 개 수준으로 줄어듦, 메모리 감소 측정, 응답 품질 비교(같은 에포크에서 비슷하거나 약간 낮을 수 있음), 원인 분석." },

    { type: "table", title: "LoRA 문제 해결표", head: ["증상", "가능한 원인", "확인·해결"], colW: [3.4, 4.3, 4.6],
      rows: [["손실이 전혀 안 줄어듦", "LoRA 파라미터가 옵티마이저에 없음", "requires_grad 인 파라미터 수 출력"], ["처음부터 성능이 크게 바뀜", "B 초기값이 0 이 아님", "LoRALayer 초기화 확인"], ["학습이 불안정", "α 또는 학습률 과다", "α·lr 낮추기"], ["효과가 미미", "r 이 너무 작거나 대상 층이 적음", "r↑, 모든 Linear 대상"], ["메모리가 그대로", "기반 가중치가 requires_grad=True", "동결 확인"]] },
    { type: "grid", wide: true, title: "학습 가능 파라미터 점검 코드 읽기", data: [["for n, p in model.named_parameters():", "모든 파라미터 순회"], ["    if p.requires_grad: print(n, p.numel())", "학습되는 것만 출력"], ["→ …att.W_query.lora.A 12288", "LoRA A (768×16)"], ["→ …att.W_query.lora.B 12288", "LoRA B (16×768)"], ["→ out_head.linear.weight …", "헤드도 LoRA 래핑 여부 확인"]], colLabels: ["코드·출력 예", "의미"], fs: 13,
      frames: [{ text: ["LoRA 이외 이름이 보이면 동결이 빠진 것", "합계가 2,666,528 인지 확인 (r=16, 헤드 포함)"] }] },
    { type: "exercise", id: "E-L", title: "어댑터 바꿔 끼우기 실습", q: ["스팸 분류 LoRA 어댑터를 저장한 뒤, 새로 만든 모델(LoRA 래핑, B=0)에 불러와 테스트 정확도가 훈련 직후와 같은지 확인하세요."], hint: ["load_state_dict(strict=False)"],
      answer: "model2 = 기반 모델 + 헤드 교체 + replace_linear_with_lora; model2.load_state_dict(torch.load('lora_adapter.pth'), strict=False); 정확도 동일. strict=False 는 기반 가중치 키가 파일에 없어도 허용하기 위함." },

    { type: "flow", title: "사례 연구: 고객 문의 분류에 LoRA 적용 (가상 시나리오)", nodes: [{ t: "문의 2,000건, 5개 범주" }, { t: "GPT-2 124M + 헤드 5클래스" }, { t: "LoRA r=8, 모든 Linear" }, { t: "검증 정확도로 r·α 선택" }, { t: "어댑터 배포" }],
      frames: [0, 1, 2, 3, 4].map((i) => ({ hl: i, text: [["범주별 개수 확인 → 불균형이면 클래스 가중치 (6장)"], ["6장과 같은 방식, 출력 크기만 5"], ["학습 파라미터 약 130만 개 수준", "CPU 로도 훈련 가능"], ["r ∈ {4, 8, 16} 비교 → 성능 포화 지점 선택"], ["기반 모델은 공용, 어댑터 수 MB 만 교체"]][i] })) },
    { type: "table", title: "평가 계획 예 (분류 과제)", head: ["지표", "왜", "목표 예"], colW: [3, 5.6, 3.7],
      rows: [["정확도", "전반 성능", "기반 모델 대비 +"], ["범주별 재현율", "작은 범주 놓침 확인", "모두 0.8 이상"], ["혼동 행렬", "헷갈리는 범주 쌍", "개선 방향 파악"], ["추론 시간", "서비스 요구 충족", "요청당 100ms 이하"]] },
    { type: "bullets", title: "배포할 때 생각할 것", bullets: ["병합(merge)해 일반 모델로 배포 → 추가 지연 없음", "어댑터 분리 배포 → 여러 과제 공용, 교체 쉬움", "모델 버전·어댑터 버전·데이터 버전을 함께 기록", "입력 길이 제한과 패딩 규칙을 훈련과 같게", "주기적으로 새 데이터로 재훈련, 성능 모니터링"] },
    { type: "exercise", id: "E-M", title: "랭크별 학습 파라미터 표 만들기", q: ["GPT-2 small 의 모든 Linear 에 LoRA 를 붙일 때 r = 1, 2, 4, 8, 16, 32 의 학습 파라미터 수를 계산하는 파이썬 함수를 쓰고 표로 출력하세요 (2클래스 헤드 포함)."], hint: ["블록당 r×(768+768)×4 + r×(768+3072)×2"],
      answer: "def n(r): return 12*(4*r*1536 + 2*r*3840) + r*770 → r=16 일 때 2,666,528. r 에 정확히 비례(r=1 일 때 166,658)." },
    { type: "exercise", id: "E-N", title: "개념 확인 퀴즈", q: ["① LoRA 에서 학습되는 행렬 두 개의 모양은? (d_in, d_out, r) ② QLoRA 에서 4비트로 저장하는 것은? ③ 어댑터만 저장할 때 파일에 들어가는 것은? ④ 라이브러리의 lora_alpha=32, r=16 이면 실제 배율은?"], hint: ["α/r"],
      answer: "① A: [d_in, r], B: [r, d_out] ② 기반 모델 가중치 ③ LoRA A, B (그리고 새로 만든 헤드 등 학습한 층) ④ 32/16 = 2" },

    { type: "grid", wide: true, title: "LoRA 실험 기록 양식", data: [["r", "α", "대상 층", "학습 파라미터", "시간", "검증 정확도"], ["4", "4", "모든 Linear", "", "", ""], ["16", "16", "모든 Linear", "2,666,528", "", ""], ["16", "16", "q, v 만", "", "", ""], ["64", "64", "모든 Linear", "", "", ""]], fs: 13,
      frames: [{ hl: [[2, 3]], text: ["직접 채워 비교 — 슬라이드 계산식으로 학습 파라미터를 먼저 예측"] }] },
    { type: "exercise", id: "E-O", title: "α 영향 실험", q: ["r=16 고정, α = 1, 16, 64 로 훈련해 첫 에포크 손실 곡선과 최종 정확도를 비교하세요. 이 부록 구현에서 α 의 역할을 한 문장으로 정리하세요."], hint: ["α 는 LoRA 출력의 배율"],
      answer: "α 가 작으면 보정이 약해 학습이 느리고, 너무 크면 초반 손실이 튀며 불안정. 이 구현에서 α 는 LoRA 경로 출력에 곱하는 배율이라 학습률을 키운 것과 비슷한 효과." },
    { type: "bullets", title: "부록 E 이후 공부 방향", bullets: ["Hugging Face PEFT 로 더 큰 공개 모델에 LoRA 적용", "QLoRA 로 노트북 GPU 에서 수십억 파라미터 모델 미세 튜닝", "7장 지시 튜닝 + LoRA 조합", "선호도 튜닝(DPO)에도 LoRA 를 함께 쓰는 경우가 많음", "평가 방법(7장)을 함께 익혀 결과를 설명할 수 있게"] },

    { type: "deriv", title: "병합 전후 출력이 같은지 손으로 확인", lead: "앞의 작은 예: W=I, A=[[0.1],[0.2]], B=[[0.5, −0.5]], α=2",
      lines: [
        { eq: "ΔW = α·A·B = 2 × [[0.05, −0.05], [0.1, −0.1]]", why: "A·B 는 2×2" },
        { eq: "= [[0.1, −0.1], [0.2, −0.2]]", why: "" },
        { eq: "W' = I + ΔW = [[1.1, −0.1], [0.2, 0.8]]", why: "병합된 가중치" },
        { eq: "x·W' = [1, 2]·W' = [1.5, 1.5]", why: "LoRA 경로 결과와 같음 ✓" }] },
    { type: "exercise", id: "E-P", title: "종합 보고서: 세 가지 미세 튜닝 비교", level: "종합", q: ["스팸 분류에서 ① 헤드만 ② 마지막 블록(6장) ③ LoRA(r=16) 를 같은 시드로 훈련해 학습 파라미터·시간·메모리·테스트 정확도를 표로 비교하고, 상황별 추천을 쓰세요."], hint: ["torch.cuda.max_memory_allocated (GPU) 또는 psutil (CPU)"],
      answer: "평가: 공정한 비교(같은 데이터·시드·에포크), 측정 방법 명시, 정확도는 ②③ 이 비슷하고 ① 이 낮은 경향, LoRA 의 메모리·저장 이점과 한계를 근거로 추천." },

    { type: "flow", title: "부록 E 핵심 정리", nodes: [{ t: "W 동결" }, { t: "ΔW = A·B (저랭크)" }, { t: "B=0 시작" }, { t: "적은 파라미터로 학습" }, { t: "병합·교체 자유" }],
      frames: [0, 1, 2, 3, 4].map((i) => ({ hl: i, text: [["사전 훈련 지식 보존"], ["업데이트를 작은 두 행렬로 표현"], ["처음엔 원래 모델과 동일한 출력"], ["메모리·저장 공간 절약"], ["배포 시 추가 지연 없음, 과제별 어댑터"]][i] })) },
  ],
  end: [
    { type: "table", title: "6장 방식 vs LoRA 정리", head: ["", "6장 (마지막 블록)", "LoRA (r=16)"], colW: [3, 4.6, 4.7],
      rows: [["학습 파라미터", "7,090,946", fmtN(totalLoRA(16))], ["저장 크기 (과제별)", "모델 전체 또는 블록", "어댑터 수 MB"], ["표현 변경 범위", "마지막 블록만", "모든 층에 조금씩"], ["추론 속도", "그대로", "merge 하면 그대로"]] },
    { type: "exercise", id: "E-E", title: "종합: 7장에 LoRA 적용", level: "종합", q: ["7장 지시 미세 튜닝 코드에서 전체 학습 대신 LoRA(r=16)를 적용하려면 무엇을 바꿔야 하나요? 메모리 사용량은 어떻게 달라질까요?"], hint: ["replace_linear_with_lora, requires_grad"],
      answer: "모델 로드 후 모든 파라미터 requires_grad=False → replace_linear_with_lora(model, rank=16, alpha=16) → 옵티마이저에 학습 가능한 파라미터만 전달. 기울기·AdamW 상태가 LoRA 파라미터만큼만 필요해 메모리가 크게 줄어듭니다(가중치 자체 메모리는 그대로)." },
  ],
};
