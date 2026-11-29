// 5장 확장: 사전 훈련 — 개념 해설, 손계산, 단계 그림, 연습문제 (강의용으로 새로 작성)
const M = require("./_math");
const vocab = ["closer", "every", "effort", "forward", "inches", "moves", "pizza", "toward", "you"];
const logits = [4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79];
const pr = (t) => M.softmax(logits.map((z) => z / t));
const ce = (p, k) => -Math.log(p[k]);
const tgt = [0.10, 0.60, 0.20, 0.10];

module.exports = {
  start: [
    { type: "flow", title: "5장 전체 흐름", lead: "4장의 무작위 GPT 를 '말이 되는' 모델로 만드는 과정입니다.", nodes: [{ t: "손실 정의", sub: "교차 엔트로피" }, { t: "데이터 분할", sub: "train / val" }, { t: "훈련 루프", sub: "AdamW" }, { t: "디코딩 전략", sub: "온도·top-k" }, { t: "저장·로드", sub: "state_dict" }, { t: "GPT-2 가중치", sub: "OpenAI" }],
      frames: [0, 2, 3, 5].map((i) => ({ hl: i, text: [{ 0: "모델 출력이 정답에서 얼마나 먼지 숫자 하나로", 2: "손실을 줄이는 방향으로 가중치 업데이트 반복", 3: "같은 모델로 더 자연스러운 문장 뽑기", 5: "직접 훈련 대신 대규모 사전 훈련 가중치 사용 → 6·7장의 출발점" }[i]] })) },
    { type: "table", title: "5장에서 쓰는 함수 지도", head: ["함수", "하는 일", "입력 → 출력"], colW: [3.4, 4.8, 4.1],
      rows: [["`text_to_token_ids`", "문자열 → ID 텐서", "str → [1, n]"], ["`token_ids_to_text`", "ID 텐서 → 문자열", "[1, n] → str"], ["`calc_loss_batch`", "배치 하나의 손실", "(x, y) → 스칼라"], ["`calc_loss_loader`", "로더 평균 손실", "DataLoader → float"], ["`train_model_simple`", "훈련 루프 전체", "→ 손실 기록"], ["`generate`", "온도·top-k 생성", "[1, n] → [1, n+k]"], ["`load_weights_into_gpt`", "GPT-2 가중치 복사", "params → model"]] },
  ],
  "S:1": [
    { type: "formula", title: "교차 엔트로피 손실", eqs: [{ eq: "L = −(1/N) Σᵢ log pᵢ(yᵢ)", note: "정답 토큰에 준 확률의 로그를 평균" }, { eq: "perplexity = exp(L)", note: "'몇 개 중 하나를 고르는 정도로 헷갈리나'" }],
      vars: [["N", "예측 개수 (배치 × 길이)"], ["pᵢ(yᵢ)", "i번째 위치에서 정답 토큰의 확률"], ["log", "자연로그"], ["L", "작을수록 좋음 (최솟값 0)"]],
      bullets: ["정답 확률 1 → 손실 0", "정답 확률이 작을수록 손실이 급격히 커짐", "무작위 모델: p ≈ 1/50257 → L ≈ 10.8"] },
    { type: "deriv", title: "손실 손계산: 4개 위치", lead: `정답 토큰에 준 확률 = [${tgt.join(", ")}]`,
      lines: [
        ...tgt.map((p, i) => ({ eq: `−log(${p}) = ${M.r(-Math.log(p), 4)}`, why: `위치 ${i}` })),
        { eq: `평균 L = ${M.r(M.mean(tgt.map((p) => -Math.log(p))), 4)}`, why: "교차 엔트로피" },
        { eq: `perplexity = ${M.r(Math.exp(M.mean(tgt.map((p) => -Math.log(p)))), 2)}`, why: "약 이 개수의 후보 중 고르는 수준", say: "[강의 대본] 무작위 GPT 의 손실 10.8 은 perplexity 약 5만, 즉 어휘 전체에서 무작위로 고르는 수준입니다." }] },
    { type: "table", title: "확률과 손실의 관계", head: ["정답 확률", "−log p", "해석"], colW: [3, 3, 6.3],
      rows: [[1.0, "완벽"], [0.9, "매우 좋음"], [0.5, "반반"], [0.1, "10개 중 하나"], [0.01, "100개 중 하나"], [1 / 50257, "무작위 수준"]].map(([p, t]) => [p < 0.001 ? "1/50257" : String(p), M.r(-Math.log(p), 3).toFixed(3), t]) },
    { type: "flow", title: "cross_entropy 에 넣기 전 모양 맞추기", nodes: [{ t: "logits [2, 3, 50257]" }, { t: "flatten(0, 1)", sub: "[6, 50257]" }, { t: "targets [2, 3]" }, { t: "flatten()", sub: "[6]" }, { t: "F.cross_entropy", sub: "스칼라" }],
      frames: [{ hl: 1, text: ["배치와 위치를 하나로 합쳐 '예측 6개'로 만듦"] }, { hl: 4, text: ["내부에서 log_softmax + 정답 위치 선택 + 평균을 한 번에", "직접 softmax 를 하지 않는 이유: 수치 안정성"] }] },

    { type: "deriv", title: "log-softmax 를 쓰는 이유 (수치 안정성)", lead: "로짓 z = [1000, 1001, 1002] 를 그대로 softmax 하면?",
      lines: [
        { eq: "exp(1000) → inf (float32 넘침)", why: "그대로 계산하면 inf/inf = nan" },
        { eq: "z − max(z) = [−2, −1, 0]", why: "최댓값을 빼도 softmax 는 같음" },
        { eq: `softmax = ${M.fmt(M.softmax([-2, -1, 0]), 4)}`, why: "안전하게 계산" },
        { eq: "log softmax(z)ᵢ = zᵢ − max − log Σ exp(z − max)", why: "로그도 같은 방식으로 안정적", say: "[강의 대본] F.cross_entropy 는 내부에서 이 방식을 쓰므로 직접 softmax 후 log 를 취하는 것보다 정확합니다." }] },
    { type: "exercise", id: "5-M", title: "cross_entropy 직접 구현", q: ["logits [6, V] 와 targets [6] 이 주어졌을 때 `F.cross_entropy` 와 같은 값을 내는 코드를 log_softmax 와 인덱싱으로 직접 작성하고 결과를 비교하세요."], hint: ["torch.log_softmax(logits, dim=-1)", "[torch.arange(6), targets]"],
      answer: "lp = torch.log_softmax(logits, dim=-1); loss = -lp[torch.arange(len(targets)), targets].mean(); torch.allclose(loss, F.cross_entropy(logits, targets)) → True" },
    { type: "bullets", title: "훈련 / 검증 데이터를 나누는 이유", bullets: ["훈련 손실만 보면 '외운 것'과 '배운 것'을 구분할 수 없음", "검증 데이터는 업데이트에 쓰지 않고 성능 측정에만 사용", "훈련 손실 ↓ + 검증 손실 ↓ → 일반화 중", "훈련 손실 ↓ + 검증 손실 ↑ → 과적합 시작", "이 장은 90% / 10% 로 단순 분할 (데이터가 매우 작음)"], side: { title: "주의", text: ["검증 데이터가 너무 작으면 손실 값이 흔들림", "실무는 수십억 토큰 단위"] } },
    { type: "exercise", id: "5-A", title: "손실에서 확률 역산", q: ["어떤 모델의 검증 손실이 6.0 이라면 정답 토큰에 평균적으로 얼마 정도의 확률을 주는 셈인가요? perplexity 는?", "손실 3.0 이면?"], hint: ["p ≈ exp(−L)"],
      answer: `L=6: p ≈ e^-6 ≈ ${M.r(Math.exp(-6), 4)}, perplexity ≈ ${M.r(Math.exp(6), 0)}. L=3: p ≈ ${M.r(Math.exp(-3), 3)}, perplexity ≈ ${M.r(Math.exp(3), 1)} (기하평균 기준)` },
  ],
  "S:2": [
    { type: "flow", title: "훈련 루프 한 번(배치 하나)", vertical: true, nodes: [{ t: "optimizer.zero_grad()", sub: "이전 기울기 지우기" }, { t: "loss = calc_loss_batch(x, y)", sub: "순전파" }, { t: "loss.backward()", sub: "역전파: 모든 파라미터의 기울기" }, { t: "optimizer.step()", sub: "가중치 업데이트" }, { t: "tokens_seen += x.numel()", sub: "진행 기록" }, { t: "eval_freq 마다 evaluate_model", sub: "train/val 손실" }],
      frames: [0, 2, 3, 5].map((i) => ({ hl: i, h: ["zero_grad", "", "backward", "step", "", "평가"][i], text: [{ 0: ["파이토치는 기울기를 **누적**함", "지우지 않으면 이전 배치 기울기가 더해짐"], 2: ["자동 미분(부록 A)으로 1.6억 개 파라미터의 기울기 계산"], 3: ["AdamW 규칙으로 각 파라미터를 조금씩 이동"], 5: ["model.eval() → 손실 계산 → model.train()", "그래프 그릴 데이터 수집"] }[i]].flat() })) },
    { type: "deriv", title: "경사 하강법 한 걸음 (스칼라 예)", lead: "손실 L(w) = (w − 3)², 시작 w = 0, 학습률 η = 0.1",
      lines: (() => { let w = 0; const out = []; for (let i = 0; i < 5; i++) { const g = 2 * (w - 3); const nw = w - 0.1 * g; out.push({ eq: `w${i + 1} = ${M.r(w, 3)} − 0.1 × ${M.r(g, 3)} = ${M.r(nw, 3)}`, why: `L = ${M.r((nw - 3) ** 2, 3)}` }); w = nw; } return out; })() },

    { type: "deriv", title: "Adam 한 걸음 손계산 (파라미터 1개)", lead: "기울기 g = 0.5, β₁=0.9, β₂=0.999, η=0.001, 첫 스텝(t=1)",
      lines: [
        { eq: "m = 0.9·0 + 0.1·0.5 = 0.05", why: "1차 모멘트" },
        { eq: "v = 0.999·0 + 0.001·0.25 = 0.00025", why: "2차 모멘트" },
        { eq: "m̂ = 0.05 / (1−0.9) = 0.5", why: "편향 보정" },
        { eq: "v̂ = 0.00025 / (1−0.999) = 0.25", why: "편향 보정" },
        { eq: "Δw = −0.001 · 0.5 / (√0.25 + 1e-8) = −0.001", why: "첫 걸음은 기울기 크기와 무관하게 ≈ η", say: "[강의 대본] Adam 은 기울기의 크기를 표준화하므로 파라미터마다 비슷한 보폭으로 움직입니다. 크기가 제각각인 1.6억 개 파라미터를 훈련하기에 유리합니다." }] },
    { type: "bullets", title: "가중치 감쇠(weight decay)의 직관", bullets: ["매 스텝 w ← w − η·λ·w 를 추가로 적용 (λ = 0.1)", "큰 가중치를 조금씩 줄여 '단순한' 모델을 선호하게 함", "과적합 억제 효과 → 작은 데이터에서 특히 중요", "보통 편향·LayerNorm 파라미터에는 적용하지 않는 경우가 많음 (이 장 코드는 단순화)", "AdamW 의 W 는 이 감쇠를 Adam 업데이트와 분리해 적용한다는 뜻"] },
    { type: "table", title: "AdamW 가 하는 일", head: ["요소", "역할", "이 장 설정"], colW: [3, 6, 3.3],
      rows: [["1차 모멘트 m", "기울기의 이동 평균 → 방향 안정화", "β₁ = 0.9"], ["2차 모멘트 v", "기울기 제곱 이동 평균 → 파라미터별 보폭 조절", "β₂ = 0.999"], ["학습률 η", "한 걸음의 크기", "0.0004"], ["가중치 감쇠", "가중치를 0 쪽으로 조금씩 당김 (과적합 억제)", "0.1"], ["'W'", "감쇠를 기울기와 분리해 적용 (Adam 과 차이)", "—"]] },
    { type: "grid", title: "손실 곡선 읽기 (슬라이드 5.2 훈련 경향)", data: [[0, 9.82, 9.93], [1, 6.62, 7.05], [2, 5.33, 6.46], [3, 4.23, 6.19], [5, 2.42, 6.13], [7, 1.20, 6.20], [9, 0.39, 6.45]], colLabels: ["에포크", "훈련 손실", "검증 손실"], fmt: 2,
      frames: [{ hl: [[1, 1], [1, 2]], text: ["초반: 둘 다 빠르게 감소 (언어의 기본 패턴 학습)"] }, { hl: [[4, 2]], text: ["검증 손실이 6 근처에서 멈춤"] }, { hl: [[6, 1], [6, 2]], text: ["훈련 손실은 계속 ↓, 검증은 ↑ → 과적합", "작은 데이터(소설 한 편)로 1.6억 파라미터를 훈련했기 때문"] }], notes: "[강의 대본] 숫자는 실행 환경에 따라 조금 다를 수 있는 대표 경향입니다. 실습 5-2 에서 자기 그래프와 비교하게 합니다." },

    { type: "flow", title: "evaluate_model 이 하는 일", nodes: [{ t: "model.eval()" }, { t: "no_grad 로 train 손실", sub: "eval_iter 배치만" }, { t: "no_grad 로 val 손실" }, { t: "model.train()" }],
      frames: [{ hl: 1, text: ["전체 데이터 대신 앞의 eval_iter 개 배치만 써서 빠르게 추정", "그래서 기록된 훈련 손실은 근사값"] }, { hl: 3, text: ["평가가 끝나면 반드시 훈련 모드로 복귀", "드롭아웃이 다시 켜짐"] }] },
    { type: "exercise", id: "5-O", title: "평가 빈도 정하기", q: ["eval_freq=5 와 eval_freq=1 은 각각 어떤 장단점이 있나요? 데이터가 매우 클 때는 어떻게 정할까요?"], hint: ["평가도 계산 비용"],
      answer: "eval_freq=1: 곡선이 촘촘하지만 평가 비용이 커 훈련이 느려짐. 5: 비용 절약, 곡선은 성김. 대규모 데이터에서는 스텝 수 기준(예: 수천 스텝마다)으로 정하고 eval_iter 로 평가 배치 수도 제한합니다." },
    { type: "exercise", id: "5-B", title: "zero_grad 를 빼면?", q: ["훈련 루프에서 `optimizer.zero_grad()` 를 지우고 실행하면 어떤 일이 생기나요? 손실 곡선은 어떻게 변할까요?"], hint: ["기울기 누적"],
      answer: "각 step 의 기울기가 이전 배치들의 기울기 합이 되어 업데이트 크기가 계속 커집니다. 손실이 불안정하게 튀거나 발산(nan)할 수 있습니다. (의도적으로 누적하는 '그레이디언트 누적' 기법은 일정 횟수마다 zero_grad 를 호출합니다.)" },
  ],
  "S:3": [
    { type: "table", title: "온도에 따른 확률 분포 (슬라이드 어휘 9개)", lead: "같은 로짓을 온도 T 로 나눈 뒤 softmax", head: ["토큰", "T = 0.1", "T = 1", "T = 5"], colW: [3, 3.1, 3.1, 3.1],
      rows: vocab.map((w, i) => [w, ...[0.1, 1, 5].map((t) => M.r(pr(t)[i], 3).toFixed(3))]), note: "T<1 이면 최댓값(forward)에 몰리고, T>1 이면 고르게 퍼집니다." },
    { type: "deriv", title: "온도 스케일링 손계산 (forward vs toward)", lead: "로짓 forward = 6.75, toward = 6.28 두 개만 비교",
      lines: [0.5, 1, 2].map((t) => { const a = Math.exp(6.75 / t), b = Math.exp(6.28 / t); return { eq: `T=${t}: P(forward)/P(toward) = e^((6.75−6.28)/${t}) = ${M.r(a / b, 3)}`, why: t < 1 ? "차이가 커짐" : t > 1 ? "차이가 줄어듦" : "원래 비율" }; }) },
    { type: "grid", title: "top-k 필터링 단계별 (k=3)", data: [logits, [...logits].map((z) => (z >= [...logits].sort((a, b) => b - a)[2] ? z : "-inf")), (() => { const thr = [...logits].sort((a, b) => b - a)[2]; return M.softmax(logits.map((z) => (z >= thr ? z : -Infinity))).map((p) => M.r(p, 3)); })()], rowLabels: ["로짓", "top-3 마스킹", "softmax"], colLabels: vocab,
      frames: [{ hlRow: 0, text: ["큰 값 3개: forward 6.75, toward 6.28, closer 4.51"] }, { hlRow: 1, text: ["나머지는 -inf 로 바꿔 선택 불가"] }, { hlRow: 2, text: ["남은 3개만으로 확률 재계산 → 이 중에서 샘플링", "엉뚱한 토큰(pizza 등)이 나올 가능성을 0으로"] }] },

    { type: "grid", wide: true, title: "generate 함수 안에서 일어나는 일 (T=1.4, k=25 예)", data: [["idx_cond = idx[:, -1024:]", "문맥 자르기"], ["logits = model(idx_cond)[:, -1, :]", "마지막 위치"], ["top_k → min_val 미만 -inf", "후보 25개"], ["logits / 1.4", "온도 적용"], ["probs = softmax → multinomial", "샘플링"], ["eos_id 이면 중단", "선택 사항"], ["torch.cat((idx, idx_next), dim=1)", "이어 붙이기"]], colLabels: ["코드", "의미"],
      frames: [2, 3, 4].map((r) => ({ hlRow: r, text: [{ 2: "top-k 먼저: 후보를 25개로 줄임", 3: "온도는 남은 후보 사이의 확률 차이를 조절", 4: "확률에 비례해 하나 뽑기 → 실행마다 다른 문장 (시드로 고정 가능)" }[r]] })) },
    { type: "table", title: "디코딩 전략 비교", head: ["전략", "설정", "특징", "쓰임"], colW: [2.6, 2.8, 4.2, 2.7],
      rows: [["탐욕", "argmax", "항상 같은 결과, 반복에 빠지기 쉬움", "정답이 하나인 작업"], ["확률 샘플링", "T=1", "다양하지만 가끔 엉뚱함", "—"], ["온도", "T=0.7 등", "다양성 조절", "창작·대화"], ["top-k", "k=25~50", "후보 수 제한", "일반 생성"], ["top-p", "p=0.9", "누적 확률로 후보 수 자동 조절", "실무 기본값"]] },
    { type: "exercise", id: "5-C", title: "온도 극한", q: ["온도 T → 0 과 T → ∞ 일 때 softmax(z/T) 는 각각 어떤 분포가 되나요? 생성 결과는?"], hint: ["T 가 작으면 차이가 무한히 커짐"],
      answer: "T→0: 최댓값 위치만 1인 원-핫 → 탐욕 디코딩과 같음. T→∞: 모든 토큰 확률이 1/V 로 같은 균등 분포 → 완전 무작위 단어 나열." },
    { type: "exercise", id: "5-D", title: "top-k 와 온도의 순서", q: ["generate 함수는 top-k 필터 후 온도로 나눕니다. 순서를 바꿔 온도로 먼저 나누고 top-k 를 하면 결과가 달라지나요?"], hint: ["양수로 나누면 순위는 그대로"],
      answer: "달라지지 않습니다. 양수 T 로 나누어도 로짓의 순위가 유지되므로 같은 k 개가 선택되고, 남은 값들도 같은 T 로 나뉜 상태라 softmax 결과가 같습니다." },
  ],
  "S:4": [
    { type: "table", title: "저장 대상 정리", head: ["무엇", "코드", "언제 필요"], colW: [3, 5.3, 4],
      rows: [["모델 가중치만", "`torch.save(model.state_dict(), 'model.pth')`", "추론·배포"], ["가중치 + 옵티마이저", "`{'model_state_dict':…, 'optimizer_state_dict':…}`", "훈련 이어 하기"], ["불러오기", "`model.load_state_dict(torch.load(p, weights_only=True))`", "같은 구조의 모델 객체 필요"], ["장치 맞추기", "`map_location=device`", "GPU 저장 → CPU 로드"]] },
    { type: "bullets", title: "왜 옵티마이저 상태도 저장하나", bullets: ["AdamW 는 파라미터마다 m, v 두 개의 이동 평균을 가짐", "새 옵티마이저로 다시 시작하면 m, v 가 0 → 처음 몇 단계 보폭이 달라짐", "그래서 '이어서 훈련'하려면 옵티마이저 상태가 필요", "크기: 파라미터의 약 2배 → 124M 모델 체크포인트 ≈ 1.9GB", "추론만 할 거면 가중치만 저장 (≈ 650MB)"] },
    { type: "exercise", id: "5-E", title: "체크포인트 크기 계산", q: ["GPT-2 small(가중치 공유 없음, 163,009,536개)의 ① 가중치만 ② 가중치+AdamW 상태 를 float32 로 저장할 때 크기는?"], hint: ["AdamW 상태 = 2배"],
      answer: `① ${M.r(163009536 * 4 / 1024 ** 2, 0)} MB ② ${M.r(163009536 * 12 / 1024 ** 3, 2)} GB (가중치 1 + m 1 + v 1 = 3배)` },
  ],
  "S:5": [
    { type: "table", title: "GPT-2 체크포인트 이름 → 우리 모델", head: ["OpenAI params", "우리 GPTModel", "주의"], colW: [3.8, 4.6, 3.9],
      rows: [["wte", "tok_emb.weight", "출력층에도 같은 값"], ["wpe", "pos_emb.weight", ""], ["blocks[b].attn.c_attn.w", "att.W_query/W_key/W_value", "3등분 후 전치(.T)"], ["blocks[b].attn.c_proj", "att.out_proj", "전치"], ["blocks[b].mlp.c_fc / c_proj", "ff.layers[0] / [2]", "전치"], ["blocks[b].ln_1 / ln_2 (g, b)", "norm1 / norm2 (scale, shift)", ""], ["g, b (최종)", "final_norm", ""]] },
    { type: "bullets", title: "왜 전치(.T)가 필요한가", bullets: ["OpenAI 원본(텐서플로)은 가중치를 [입력, 출력] 모양으로 저장", "파이토치 nn.Linear.weight 는 [출력, 입력]", "그래서 Linear 가중치는 모두 `.T` 로 바꿔 넣음", "`assign()` 함수가 모양이 다르면 바로 오류를 내도록 확인", "모양이 같은 정사각 행렬(768×768)은 전치를 빠뜨려도 오류가 안 남 → 결과만 이상해짐 (주의!)"], side: { title: "디버깅 팁", text: ["로드 후 'Every effort moves you' 생성이 자연스러운지 확인", "이상하면 전치·분할 순서 점검"] } },
    { type: "exercise", id: "5-F", title: "c_attn 분할", q: ["`c_attn.w` 의 모양이 [768, 2304] 일 때 `np.split(…, 3, axis=-1)` 로 나눈 각 조각의 모양과, nn.Linear 에 넣기 위한 최종 모양은?"], hint: ["2304 = 3 × 768"],
      answer: "각 조각 [768, 768] (q, k, v 순서). nn.Linear(768, 768).weight 는 [out, in]=[768, 768] 이므로 .T 로 전치해 넣습니다. 정사각이라 모양 오류가 안 나므로 전치를 빠뜨리지 않도록 주의." },
  ],

  "E:1": [
    { type: "grid", title: "위치별 정답 확률 꺼내기 (개념 예)", lead: "probas[배치, 위치, 정답ID] 를 골라 모으는 연산 = 고급 인덱싱", data: [["every", "effort", "moves"], [" effort", " moves", " you"], [0.00003, 0.00002, 0.00001], [10.4, 10.8, 11.5]], rowLabels: ["입력", "정답", "정답 확률", "−log p"],
      frames: [{ hlRow: 2, text: ["`probas[0, [0,1,2], targets[0]]`", "훈련 전 모델은 정답에 1/50257 근처의 확률을 줌 (예시 값)"] }, { hlRow: 3, text: ["−log 를 취하면 10~11 → 평균이 초기 손실", "훈련 목표: 이 확률들을 1 쪽으로 끌어올리기"] }] },
    { type: "table", title: "작은 데이터셋에서의 손실 계산 비용", head: ["항목", "값"], colW: [6, 6.3],
      rows: [["the-verdict.txt 토큰", "5,145"], ["훈련(90%) 토큰", "≈ 4,630"], ["context 256, stride 256 훈련 샘플", "≈ 18 (배치 2 → 9 배치)"], ["검증 샘플", "≈ 2"], ["한 에포크 처리 토큰", "≈ 4,600"]], note: "실제 값은 len(train_loader) 등으로 확인. 10 에포크 동안 같은 데이터를 10번 보게 됨." },
    { type: "exercise", id: "5-H", title: "초기 손실 예측", q: ["훈련 전 GPT 의 손실이 약 10.8 이 나오는 이유를 어휘 크기로 설명하고, 어휘가 1,000 개인 모델이라면 초기 손실이 얼마일지 예측하세요."], hint: ["균등 분포의 교차 엔트로피 = ln V"],
      answer: `무작위 초기화 모델은 거의 균등 분포 → L ≈ ln(50257) = ${M.r(Math.log(50257), 2)}. 어휘 1,000개면 ln(1000) = ${M.r(Math.log(1000), 2)}. 초기 손실이 이 값과 크게 다르면 구현 오류를 의심.` },
  ],
  "E:2": [
    { type: "table", title: "학습률에 따른 경사 하강 (L=(w−3)², 시작 0, 10걸음)", head: ["학습률 η", "10걸음 후 w", "결과"], colW: [3, 4, 5.3],
      rows: [0.01, 0.1, 0.5, 0.9, 1.1].map((eta) => { let w = 0; for (let i = 0; i < 10; i++) w -= eta * 2 * (w - 3); return [String(eta), M.r(w, 3).toFixed(3), eta < 0.05 ? "너무 느림" : eta <= 0.5 ? "잘 수렴" : eta < 1 ? "진동하며 수렴" : "발산"]; }), note: "LLM 도 같은 원리: 학습률이 크면 손실이 튀거나 nan, 작으면 훈련이 오래 걸림 → 부록 D 의 웜업·감쇠" },
    { type: "bullets", title: "훈련 중 '샘플 생성'으로 진행 확인", bullets: ["`generate_and_print_sample` 이 에포크마다 같은 시작 문장으로 생성", "초반: 'Every effort moves you,,,,,,' 처럼 반복·구두점", "중반: 문법은 맞지만 의미가 어색한 문장", "후반: 소설 원문을 그대로 외워 출력 → 과적합 신호", "손실 숫자보다 사람이 읽는 샘플이 더 직관적인 진단 도구"] },
    { type: "table", title: "훈련 시간 감각", head: ["환경", "5.2 훈련(10 에포크)", "비고"], colW: [3.5, 3.8, 5.0],
      rows: [["노트북 CPU", "5~10분", "슬라이드 예시"], ["Apple M 시리즈 (mps)", "1~3분", "device='mps'"], ["Colab T4 GPU", "수십 초", "무료"], ["GPT-2 원 사전 훈련", "수천 GPU·일", "약 40GB 텍스트"]], note: "시간은 대략적인 범위입니다. 실습 5-2 에서 자기 환경 값을 기록하세요." },
    { type: "exercise", id: "5-I", title: "tokens_seen 계산", q: ["batch_size=2, context_length=256 으로 9 배치짜리 에포크를 10번 돌면 tokens_seen 은 얼마인가요?"], hint: ["x.numel() = batch × length"],
      answer: `2 × 256 × 9 × 10 = ${(2 * 256 * 9 * 10).toLocaleString("en-US")}` },
  ],
  "E:3": [
    { type: "grid", title: "1,000번 샘플링 기대 횟수 (확률 × 1000)", data: [0.1, 1, 5].map((t) => pr(t).map((p) => Math.round(p * 1000))), rowLabels: ["T=0.1", "T=1", "T=5"], colLabels: vocab,
      frames: [{ hlRow: 0, text: ["T=0.1: 거의 항상 forward"] }, { hlRow: 1, text: ["T=1: forward·toward 가 대부분, closer 가끔"] }, { hlRow: 2, text: ["T=5: pizza 같은 엉뚱한 단어도 자주", "슬라이드 5.3.1 출력과 비교 (샘플 수는 무작위라 조금 다름)"] }] },
    { type: "deriv", title: "top-p(누적 확률) 필터 손계산 (p = 0.9, T = 1)", lead: "확률을 큰 순서로 정렬해 누적 합이 p 를 넘을 때까지만 남김",
      lines: (() => { const P = pr(1).map((p, i) => [vocab[i], p]).sort((a, b) => b[1] - a[1]); let c = 0; const out = []; for (const [w, p] of P.slice(0, 4)) { c += p; out.push({ eq: `${w}: ${M.r(p, 4)} → 누적 ${M.r(c, 4)}`, why: c - p < 0.9 ? "남김" : "제외 (이미 0.9 넘음)" }); } return out; })() },
    { type: "bullets", title: "top-k 와 top-p 의 차이", bullets: ["top-k: 항상 k 개 후보 → 확신할 때도 엉뚱한 후보가 끼고, 불확실할 때는 후보가 부족", "top-p: 확률 질량 기준 → 확신할 때는 1~2개, 불확실할 때는 많은 후보", "그래서 실무 API 의 기본은 top-p (예: 0.9~0.95)", "둘을 함께 쓰기도 함 (k 상한 + p)", "실습 5-4 에서 top-p 를 직접 구현"] },
    { type: "exercise", id: "5-J", title: "반복을 막는 방법", q: ["탐욕 디코딩에서 같은 구절이 반복되는 현상이 자주 생깁니다. 이 장의 방법 외에 반복을 줄이는 아이디어를 두 가지 제안하세요."], hint: ["이미 나온 토큰의 로짓 조정"],
      answer: "예: ① repetition penalty — 이미 생성된 토큰의 로짓을 일정 비율 낮춤 ② no-repeat n-gram — 같은 n-gram 이 다시 나오면 해당 토큰을 -inf 로 ③ 온도/top-p 샘플링으로 다양성 확보 ④ 빔 서치 + 길이 패널티." },
  ],
  "E:4": [
    { type: "flow", title: "훈련 이어 하기 흐름", nodes: [{ t: "훈련 중 저장", sub: "model + optimizer" }, { t: "세션 종료 (Colab 끊김)" }, { t: "같은 구조로 GPTModel 생성" }, { t: "load_state_dict ×2" }, { t: "model.train() 후 재개" }],
      frames: [{ hl: 2, text: ["state_dict 는 '값'만 담음 → 구조(클래스)는 코드로 다시 만들어야 함"] }, { hl: 4, text: ["eval 상태로 두면 드롭아웃이 꺼진 채 훈련됨 → train() 잊지 않기"] }] },
    { type: "exercise", id: "5-K", title: "weights_only=True", q: ["`torch.load(..., weights_only=True)` 옵션은 무엇을 막기 위한 것인가요?"], hint: ["pickle"],
      answer: "torch.load 는 내부적으로 pickle 을 쓰므로 신뢰할 수 없는 파일을 열면 임의 코드가 실행될 수 있습니다. weights_only=True 는 텐서·기본 자료형만 복원하도록 제한해 이런 위험을 막습니다. 최신 파이토치는 기본값이 True." },
  ],
  "E:5": [
    { type: "table", title: "다운로드되는 체크포인트 파일", head: ["파일", "내용"], colW: [4.5, 7.8],
      rows: [["checkpoint", "텐서플로 체크포인트 목록"], ["encoder.json / vocab.bpe", "BPE 어휘와 병합 규칙 (tiktoken 과 같은 내용)"], ["hparams.json", "n_vocab, n_ctx, n_embd, n_head, n_layer"], ["model.ckpt.data-…", "실제 가중치 (124M 기준 약 500MB)"], ["model.ckpt.index / meta", "변수 이름과 그래프 정보"]] },
    { type: "table", title: "공개 GPT-2 크기와 다운로드 용량", head: ["model_size", "설정 이름", "파라미터", "다운로드"], colW: [2.6, 3.6, 2.6, 3.5],
      rows: [["124M", "gpt2-small (124M)", "1.24억", "≈ 0.5 GB"], ["355M", "gpt2-medium (355M)", "3.55억", "≈ 1.4 GB"], ["774M", "gpt2-large (774M)", "7.74억", "≈ 3 GB"], ["1558M", "gpt2-xl (1558M)", "15.6억", "≈ 6 GB"]] },
    { type: "flow", title: "load_weights_into_gpt 순서", vertical: true, nodes: [{ t: "임베딩: wpe, wte" }, { t: "블록마다: c_attn → W_query/W_key/W_value (분할·전치)" }, { t: "블록마다: c_proj → out_proj" }, { t: "블록마다: mlp c_fc, c_proj → ff.layers[0], [2]" }, { t: "블록마다: ln_1, ln_2 → norm1, norm2" }, { t: "최종 g, b → final_norm" }, { t: "out_head ← wte (가중치 공유 복원)" }],
      frames: [{ hl: 1, h: "가장 실수하기 쉬운 곳", text: ["q, k, v 순서로 3등분", "가중치와 편향 모두", "qkv_bias=True 로 모델을 만들어야 편향 자리가 있음"] }, { hl: 6, h: "출력층", text: ["GPT-2 는 출력층이 토큰 임베딩과 같은 행렬", "그래서 wte 를 out_head 에도 복사"] }] },

    { type: "cards", title: "직접 훈련 vs GPT-2 가중치", cards: [
      { h: "5.2 직접 훈련", t: ["소설 한 편(5천 토큰)", "몇 분 훈련", "원문을 외워 출력", "검증 손실 ≈ 6"] },
      { h: "OpenAI GPT-2", t: ["웹 텍스트 약 40GB", "대규모 GPU 훈련", "다양한 주제의 자연스러운 문장", "같은 검증 데이터 손실이 훨씬 낮음"] },
      { h: "6·7장", t: ["GPT-2 가중치에서 출발", "적은 데이터로 미세 튜닝", "→ 분류기·지시 응답 모델"] }] },
    { type: "exercise", id: "5-N", title: "GPT-2 로 손실 재기", q: ["GPT-2 124M 가중치를 불러온 모델로 the-verdict 의 훈련·검증 손실을 계산하고 5.2 에서 직접 훈련한 모델과 비교하세요.", "검증 손실 차이가 의미하는 바는?"], hint: ["calc_loss_loader 재사용", "모델 생성 시 qkv_bias=True"],
      answer: "GPT-2 는 처음 보는 소설임에도 검증 손실이 직접 훈련한 모델보다 낮게 나오는 것이 일반적입니다(대략 3~4). 대규모 사전 훈련으로 일반적인 영어 패턴을 이미 알고 있어 일반화가 잘 된다는 뜻입니다. 정확한 값은 환경에 따라 다름." },
    { type: "exercise", id: "5-L", title: "로드 검증 방법", q: ["GPT-2 가중치를 제대로 불러왔는지 확인할 수 있는 방법을 세 가지 쓰세요."], hint: ["생성, 손실, 파라미터 비교"],
      answer: "① 'Every effort moves you' 를 탐욕 생성해 자연스러운 문장이 나오는지 ② the-verdict 검증 손실이 무작위(≈10.8)보다 크게 낮은지(≈3~4) ③ 로드 전후 특정 파라미터(예: tok_emb.weight[0, :5])가 params['wte'][0, :5] 와 같은지 비교 ④ out_head.weight 와 tok_emb.weight 가 같은지." },
  ],
  end: [
    { type: "table", title: "5장 핵심 수치 요약", head: ["항목", "값", "의미"], colW: [3.6, 3, 5.7],
      rows: [["무작위 모델 손실", "≈ 10.8", "ln(50257): 어휘 전체 무작위"], ["10 에포크 후 훈련 손실", "≈ 0.4", "소설을 거의 외움"], ["검증 손실 최저", "≈ 6", "작은 데이터의 한계"], ["GPT-2 124M 가중치", "≈ 500MB 다운로드", "대규모 사전 훈련 결과"], ["학습률 / 감쇠", "0.0004 / 0.1", "AdamW 설정"]] },

    { type: "flow", title: "5장 복습: 무작위 GPT 가 말하기까지", nodes: [{ t: "손실 10.8" }, { t: "훈련 10 에포크" }, { t: "훈련 손실 0.4" }, { t: "디코딩 조절" }, { t: "GPT-2 가중치" }],
      frames: [{ hl: 2, text: ["작은 데이터에서는 외우기만 함 (검증 손실 정체)"] }, { hl: 4, text: ["대규모 사전 훈련 결과로 일반적인 문장 생성", "6·7장 미세 튜닝의 출발점"] }] },
    { type: "exercise", id: "5-G", title: "종합: 과적합 줄이기 실험 설계", level: "종합", q: ["작은 데이터에서 과적합을 줄이는 방법을 세 가지 이상 제안하고, 각각 코드의 어디를 바꾸면 되는지 적으세요.", "그중 하나를 실제로 실행해 검증 손실 최저값을 비교하세요."], hint: ["데이터, 모델 크기, 규제, 훈련 길이"],
      answer: "예: ① 데이터 늘리기(다른 공개 도메인 소설 추가) ② 모델 축소(n_layers 4, emb_dim 256) ③ drop_rate 0.1→0.2, weight_decay 증가 ④ 조기 종료(실습 5-3) ⑤ 학습률 낮추기·웜업(부록 D). 평가: 변경 전후 검증 손실 최저값과 곡선 제시." },
  ],
};
