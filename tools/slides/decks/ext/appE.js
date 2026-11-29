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
  ],
  "E:2": [
    { type: "bullets", title: "부록 E 를 시작하기 전 확인", bullets: ["6장 CSV 파일(train/validation/test)이 작업 폴더에 있는지", "GPT-2 124M 가중치(gpt2/124M) 재사용 가능", "LLVM 충돌 방지: `import torch._dynamo` 를 텐서플로보다 먼저", "CPU 로 5 에포크 수 분~십여 분", "결과 비교를 위해 6장 정확도 기록을 준비"] },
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
  ],
  end: [
    { type: "table", title: "6장 방식 vs LoRA 정리", head: ["", "6장 (마지막 블록)", "LoRA (r=16)"], colW: [3, 4.6, 4.7],
      rows: [["학습 파라미터", "7,090,946", fmtN(totalLoRA(16))], ["저장 크기 (과제별)", "모델 전체 또는 블록", "어댑터 수 MB"], ["표현 변경 범위", "마지막 블록만", "모든 층에 조금씩"], ["추론 속도", "그대로", "merge 하면 그대로"]] },
    { type: "exercise", id: "E-E", title: "종합: 7장에 LoRA 적용", level: "종합", q: ["7장 지시 미세 튜닝 코드에서 전체 학습 대신 LoRA(r=16)를 적용하려면 무엇을 바꿔야 하나요? 메모리 사용량은 어떻게 달라질까요?"], hint: ["replace_linear_with_lora, requires_grad"],
      answer: "모델 로드 후 모든 파라미터 requires_grad=False → replace_linear_with_lora(model, rank=16, alpha=16) → 옵티마이저에 학습 가능한 파라미터만 전달. 기울기·AdamW 상태가 LoRA 파라미터만큼만 필요해 메모리가 크게 줄어듭니다(가중치 자체 메모리는 그대로)." },
  ],
};
