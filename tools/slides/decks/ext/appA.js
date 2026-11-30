// 부록 A 확장: 파이토치 — 개념 해설, 손계산, 단계 그림, 연습문제 (강의용으로 새로 작성)
const M = require("./_math");
const sig = (z) => 1 / (1 + Math.exp(-z));
// 로지스틱 회귀 한 점: x=1.1, w=2.2, b=0, y=1
const x = 1.1, w = 2.2, b = 0, y = 1;
const z = x * w + b, a = sig(z), loss = -(y * Math.log(a) + (1 - y) * Math.log(1 - a));
const dLdz = a - y, dLdw = dLdz * x, dLdb = dLdz;

module.exports = {
  start: [
    { type: "cards", title: "파이토치의 세 가지 핵심 요소", cards: [
      { h: "텐서 라이브러리", t: ["넘파이처럼 다차원 배열 계산", "GPU 에서도 같은 코드로"] },
      { h: "자동 미분 (autograd)", t: ["계산 과정을 기록해", "기울기를 자동으로 계산"] },
      { h: "딥러닝 도구", t: ["nn.Module, 손실 함수", "옵티마이저, DataLoader"] }] },
    { type: "table", title: "부록 A 와 본문 장의 연결", head: ["부록 A 내용", "다시 쓰는 곳"], colW: [5, 7.3],
      rows: [["텐서 모양·연산", "2~4장 모든 코드"], ["자동 미분", "5장 loss.backward()"], ["nn.Module", "3장 어텐션, 4장 GPTModel"], ["Dataset / DataLoader", "2장 GPTDatasetV1, 6·7장"], ["훈련 루프", "5장 train_model_simple"], ["GPU 이동", "5~7장 device 설정"]] },
  ],
  "S:1": [
    { type: "grid", title: "텐서의 차원: 스칼라부터 3차원까지", data: [["0차원 (스칼라)", "torch.tensor(1.)", "[]"], ["1차원 (벡터)", "torch.tensor([1., 2., 3.])", "[3]"], ["2차원 (행렬)", "torch.tensor([[1., 2.], [3., 4.]])", "[2, 2]"], ["3차원", "torch.zeros(2, 4, 768)", "[2, 4, 768]"]], colLabels: ["종류", "만드는 코드", ".shape"], wide: true, fs: 13,
      frames: [{ hlRow: 3, text: ["LLM 에서 가장 흔한 모양: [배치, 토큰 수, 임베딩 차원]", "어텐션 내부에서는 4차원 [배치, 헤드, 토큰, 토큰]"] }] },
    { type: "table", title: "자료형(dtype) 정리", head: ["dtype", "바이트", "쓰임"], colW: [3, 2, 7.3],
      rows: [["torch.float32", "4", "기본 실수 (훈련 기본)"], ["torch.bfloat16 / float16", "2", "메모리 절약, 최신 GPU 훈련·추론"], ["torch.int64 (long)", "8", "토큰 ID, 레이블 (기본 정수)"], ["torch.bool", "1", "마스크"]], note: "nn.Embedding 과 cross_entropy 의 타깃은 정수(long) 텐서여야 합니다." },
    { type: "table", title: "자주 쓰는 텐서 연산", head: ["연산", "예", "결과 모양"], colW: [3.2, 5.2, 3.9],
      rows: [["모양 바꾸기", "`x.view(2, 3)` / `x.reshape(2, 3)`", "[2, 3]"], ["전치", "`x.T`, `x.transpose(1, 2)`", "축 교환"], ["행렬 곱", "`a @ b`, `a.matmul(b)`", "[n, k]·[k, m] → [n, m]"], ["축 추가", "`x.unsqueeze(0)`", "[3] → [1, 3]"], ["이어 붙이기", "`torch.cat([a, b], dim=1)`", "지정 축으로 합침"], ["자료형 변환", "`x.to(torch.float32)`", "같은 모양"]] },
    { type: "deriv", title: "브로드캐스팅 규칙 손으로 따라가기", lead: "[2, 3] 텐서 + [3] 텐서",
      lines: [
        { eq: "오른쪽 끝 축부터 비교: 3 와 3", why: "같으면 통과" },
        { eq: "[3] 을 [1, 3] 으로 간주", why: "없는 축은 크기 1" },
        { eq: "크기 1 축은 2 로 늘려 복사한 것처럼 계산", why: "실제 복사는 없음" },
        { eq: "결과 [2, 3]", why: "2장 위치 임베딩 더하기와 같은 원리" }] },

    { type: "table", title: "텐서 만드는 방법 모음", head: ["함수", "예", "결과"], colW: [3.2, 4.8, 4.3],
      rows: [["torch.tensor", "`torch.tensor([[1, 2], [3, 4]])`", "주어진 값 그대로"], ["torch.zeros / ones", "`torch.zeros(2, 3)`", "0 또는 1로 채움"], ["torch.arange", "`torch.arange(5)`", "[0, 1, 2, 3, 4]"], ["torch.rand / randn", "`torch.randn(2, 3)`", "균등 / 정규 난수"], ["torch.tril / triu", "`torch.triu(torch.ones(4, 4), 1)`", "삼각 행렬 (3장 마스크)"], ["torch.from_numpy", "`torch.from_numpy(arr)`", "넘파이 배열과 메모리 공유"]] },
    { type: "bullets", title: "넘파이와 파이토치 텐서", bullets: ["문법이 매우 비슷: `.shape`, 인덱싱, 브로드캐스팅", "차이 ① 텐서는 GPU 에 올릴 수 있음", "차이 ② 텐서는 자동 미분 기록 가능", "`.numpy()` 로 변환 (CPU 텐서, 기울기 추적 없는 경우)", "5장 GPT-2 가중치는 넘파이 배열로 받아 `torch.tensor` 로 변환"] },
    { type: "exercise", id: "A-A", title: "모양 맞히기", q: ["a = torch.ones(4, 1), b = torch.ones(3) 일 때 a + b, a @ b.unsqueeze(0), torch.cat([a, a], dim=0) 의 모양은?"], hint: ["브로드캐스팅, 행렬 곱 규칙"],
      answer: "a + b → [4, 3] (브로드캐스팅), a @ b.unsqueeze(0) → [4, 1]·[1, 3] = [4, 3], torch.cat([a, a], dim=0) → [8, 1]" },
  ],
  "S:2": [
    { type: "flow", title: "로지스틱 회귀의 계산 그래프", nodes: [{ t: "x, w, b" }, { t: "z = x·w + b" }, { t: "a = σ(z)" }, { t: "L = BCE(a, y)" }],
      frames: [{ hl: 1, text: ["파이토치는 연산마다 그래프 노드를 기록", "requires_grad=True 인 텐서부터 추적"] }, { hl: 3, text: ["loss.backward() 가 이 그래프를 거꾸로 따라가며 기울기 계산"] }] },
    { type: "deriv", title: "순전파 손계산", lead: `x = ${x}, w = ${w}, b = ${b}, 정답 y = ${y}`,
      lines: [
        { eq: `z = ${x}×${w} + ${b} = ${M.r(z, 4)}`, why: "선형 결합" },
        { eq: `a = σ(z) = 1/(1+e^-z) = ${M.r(a, 4)}`, why: "시그모이드" },
        { eq: `L = −[y·log a + (1−y)·log(1−a)] = ${M.r(loss, 4)}`, why: "이진 교차 엔트로피" }] },
    { type: "deriv", title: "역전파 손계산 (연쇄 법칙)", lines: [
      { eq: `∂L/∂z = a − y = ${M.r(dLdz, 4)}`, why: "시그모이드 + BCE 의 깔끔한 결과" },
      { eq: `∂L/∂w = ∂L/∂z · x = ${M.r(dLdw, 4)}`, why: "z = xw + b 이므로 ∂z/∂w = x" },
      { eq: `∂L/∂b = ∂L/∂z · 1 = ${M.r(dLdb, 4)}`, why: "∂z/∂b = 1" },
      { eq: "torch.autograd.grad 결과와 비교", why: "슬라이드 A.4 코드 출력", say: "[강의 대본] 손으로 구한 값이 코드 출력과 같은지 확인합니다. 자동 미분은 이 연쇄 법칙을 모든 노드에 자동 적용합니다." }] },
    { type: "bullets", title: "자동 미분 사용 시 주의", bullets: ["`requires_grad=True` 인 텐서만 기울기를 가짐", "`.backward()` 는 기울기를 `.grad` 에 **더함** → 매 스텝 zero_grad", "그래프는 backward 후 해제 → 두 번 부르려면 retain_graph=True", "평가·추론은 `torch.no_grad()` 로 그래프 생성을 막아 메모리 절약", "`.detach()` 로 그래프에서 분리한 값만 꺼내기 (로그 기록 등)"] },

    { type: "deriv", title: "경사 하강 한 걸음 (로지스틱 회귀)", lead: `앞에서 구한 기울기 ∂L/∂w = ${M.r(dLdw, 4)}, 학습률 0.5`,
      lines: (() => { const nw = w - 0.5 * dLdw; const na = sig(x * nw); return [
        { eq: `w_new = ${w} − 0.5 × ${M.r(dLdw, 4)} = ${M.r(nw, 4)}`, why: "기울기 반대 방향으로 이동" },
        { eq: `a_new = σ(${x} × ${M.r(nw, 4)}) = ${M.r(na, 4)}`, why: "정답 1 에 더 가까워짐" },
        { eq: `L_new = ${M.r(-Math.log(na), 4)} (이전 ${M.r(loss, 4)})`, why: "손실 감소" }]; })() },
    { type: "exercise", id: "A-B", title: "기울기 손계산", q: ["L = (w·x − y)², x=2, y=1, w=0.75 일 때 ∂L/∂w 를 손으로 구하고, 파이토치 코드로 확인하세요."], hint: ["2(wx − y)·x"],
      answer: "wx − y = 0.5, ∂L/∂w = 2 × 0.5 × 2 = 2.0. 코드: w = torch.tensor(0.75, requires_grad=True); L = (w*2 - 1)**2; L.backward(); w.grad → tensor(2.)" },
  ],
  "S:3": [
    { type: "deriv", title: "다층 신경망 파라미터 수 (슬라이드 A.5 구조)", lead: "입력 50 → 30 → 20 → 출력 3",
      lines: [
        { eq: "층1: 50×30 + 30 = 1,530", why: "가중치 + 편향" },
        { eq: "층2: 30×20 + 20 = 620", why: "" },
        { eq: "층3: 20×3 + 3 = 63", why: "" },
        { eq: "합계 = 2,213", why: "슬라이드 코드 출력과 비교" }] },
    { type: "flow", title: "nn.Module 을 만드는 공식", vertical: true, nodes: [{ t: "class Net(nn.Module):" }, { t: "__init__: super().__init__() 후 층 정의" }, { t: "forward(self, x): 계산 순서 작성" }, { t: "model = Net(); out = model(x)" }],
      frames: [{ hl: 1, h: "왜 __init__ 에서 정의?", text: ["self 에 붙인 층의 파라미터가 자동 등록", "model.parameters() 로 한 번에 접근"] }, { hl: 3, h: "model(x) 호출", text: ["내부적으로 forward 를 부름 (훅 처리 포함)", "forward 를 직접 부르지 않기"] }] },
    { type: "flow", title: "Dataset → DataLoader → 배치", nodes: [{ t: "Dataset", sub: "__getitem__, __len__" }, { t: "DataLoader", sub: "batch_size, shuffle" }, { t: "for x, y in loader" }, { t: "배치 텐서" }],
      frames: [{ hl: 0, text: ["인덱스 하나 → 샘플 하나를 돌려주는 규칙만 정의"] }, { hl: 1, text: ["샘플을 모아 배치로 쌓고, 섞고, 병렬로 준비"] }, { hl: 3, text: ["2장 GPTDatasetV1 과 같은 구조"] }] },

    { type: "shapes", title: "MLP 순전파 모양 추적", lead: "배치 10, 입력 50 → 30 → 20 → 3", flow: [{ op: "x", shape: "[10, 50]" }, { op: "Linear+ReLU", shape: "[10, 30]" }, { op: "Linear+ReLU", shape: "[10, 20]" }, { op: "Linear", shape: "[10, 3] 로짓" }],
      points: ["Linear 는 마지막 축 크기만 바꿈", "출력은 확률이 아니라 로짓 → 손실 함수가 소프트맥스 처리", "확률이 필요하면 torch.softmax(logits, dim=1)"] },
    { type: "bullets", title: "nn.Sequential 과 직접 forward", bullets: ["`nn.Sequential(층1, 층2, …)`: 순서대로 통과만 하면 될 때 간결", "직접 forward: 잔차 연결·분기처럼 흐름이 복잡할 때", "4장 FeedForward 는 Sequential, TransformerBlock 은 직접 forward", "둘을 섞어 쓸 수 있음: 블록 목록을 Sequential 로 묶음 (trf_blocks)", "`print(model)` 로 계층 구조 확인"] },
    { type: "exercise", id: "A-C", title: "파라미터 세기", q: ["입력 768 → 3072 → 768 인 2층 MLP(편향 포함)의 파라미터 수는? 이것이 4장의 무엇과 같은가요?"], hint: ["4장 FeedForward"],
      answer: "768×3072+3072 + 3072×768+768 = 4,722,432. GPT-2 small 블록 하나의 FeedForward 와 같은 크기." },
  ],
  "S:4": [
    { type: "flow", title: "전형적인 훈련 루프", vertical: true, nodes: [{ t: "for epoch in range(num_epochs):" }, { t: "  model.train()" }, { t: "  for x, y in train_loader:" }, { t: "    logits = model(x); loss = F.cross_entropy(logits, y)" }, { t: "    optimizer.zero_grad(); loss.backward(); optimizer.step()" }, { t: "  model.eval() → 검증 정확도" }],
      frames: [{ hl: 4, h: "세 줄 공식", text: ["기울기 지우기 → 계산 → 업데이트", "5장 훈련 루프의 핵심과 같음"] }, { hl: 5, h: "평가", text: ["no_grad + eval 로 정확도 측정", "훈련 정확도와 비교해 과적합 확인"] }] },
    { type: "table", title: "모델 저장·로드 정리", head: ["작업", "코드"], colW: [3, 9.3],
      rows: [["저장", "`torch.save(model.state_dict(), 'model.pth')`"], ["로드", "`model = NeuralNetwork(2, 2); model.load_state_dict(torch.load('model.pth', weights_only=True))`"], ["확인", "`model.eval()` 후 같은 입력에 같은 출력인지"]] },

    { type: "table", title: "옵티마이저 비교", head: ["옵티마이저", "특징", "주로 쓰는 곳"], colW: [2.8, 5.6, 3.9],
      rows: [["SGD", "기울기 × 학습률만큼 이동", "기초 학습, 일부 비전 모델"], ["SGD + 모멘텀", "이전 방향을 기억해 진동 감소", "CNN 훈련"], ["Adam", "파라미터별 보폭 자동 조절", "대부분의 딥러닝"], ["AdamW", "Adam + 분리된 가중치 감쇠", "트랜스포머·LLM (5장)"]] },
    { type: "flow", title: "과적합을 알아차리는 방법", nodes: [{ t: "훈련 / 검증 분할" }, { t: "에포크마다 두 손실 기록" }, { t: "그래프 비교" }, { t: "검증 손실 최저점에서 저장" }],
      frames: [{ hl: 2, text: ["훈련 ↓ 검증 ↓: 정상", "훈련 ↓ 검증 ↑: 과적합"] }, { hl: 3, text: ["조기 종료 (5장 실습 5-3)"] }] },
    { type: "exercise", id: "A-D", title: "훈련 루프 버그", q: ["다음 루프의 문제를 찾으세요."], code: "for x, y in train_loader:\n    logits = model(x)\n    loss = F.cross_entropy(logits, y)\n    loss.backward()\n    optimizer.step()", hint: ["매 스텝 빠진 한 줄"],
      answer: "optimizer.zero_grad() 가 없어 기울기가 누적됩니다. loss.backward() 전에 호출해야 합니다." },
  ],
  "S:5": [
    { type: "table", title: "장치(device) 선택 정리", head: ["장치", "확인", "설정"], colW: [2.6, 4.6, 5.1],
      rows: [["NVIDIA GPU", "`torch.cuda.is_available()`", "`torch.device('cuda')`"], ["Apple 실리콘", "`torch.backends.mps.is_available()`", "`torch.device('mps')`"], ["CPU", "항상 가능", "`torch.device('cpu')`"]], note: "모델과 데이터를 **같은 장치**로 옮겨야 합니다: model.to(device), x.to(device)" },
    { type: "bullets", title: "GPU 가 빠른 이유와 한계", bullets: ["수천 개 코어로 행렬 곱을 병렬 계산", "작은 모델·작은 배치에서는 데이터 이동 비용 때문에 이득이 작음", "GPU 메모리가 모델·배치 크기의 상한", "여러 GPU: DDP 로 데이터 병렬 (보너스 스크립트)", "부록 A.9 실습에서 CPU 와 속도 비교"] },

    { type: "table", title: "장치별 실습 시간 기록 양식", head: ["실험", "CPU", "GPU(T4)", "Apple mps", "비고"], colW: [3.4, 2.1, 2.1, 2.1, 2.6],
      rows: [["1000×1000 행렬 곱", "", "", "", ""], ["4000×4000 행렬 곱", "", "", "", ""], ["부록 A 훈련 루프", "", "", "", ""], ["5장 10 에포크", "", "", "", ""]], note: "직접 측정해 채우세요. 학기 프로젝트 환경 선택의 근거가 됩니다." },
    { type: "exercise", id: "A-E", title: "장치 불일치 오류", q: ["'Expected all tensors to be on the same device' 오류가 났습니다. 확인할 곳 세 가지는?"], hint: ["모델, 입력, 타깃"],
      answer: "① model.to(device) 호출 여부 ② 입력 배치 x.to(device) ③ 타깃 y.to(device). 3장처럼 마스크를 일반 속성으로 둔 경우 register_buffer 사용 여부도 확인." },
  ],

  "E:1": [
    { type: "grid", title: "인덱싱과 슬라이싱 연습", lead: "x = torch.arange(12).view(3, 4)", data: [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], rowLabels: ["행0", "행1", "행2"], colLabels: ["열0", "열1", "열2", "열3"],
      frames: [{ hlRow: 1, text: ["x[1] → [4, 5, 6, 7]"] }, { hlCol: 2, text: ["x[:, 2] → [2, 6, 10]"] }, { hl: [[0, 2], [0, 3], [1, 2], [1, 3]], text: ["x[:2, 2:] → [[2, 3], [6, 7]]"] }, { hl: [[0, 3], [1, 3], [2, 3]], text: ["x[:, -1] → [3, 7, 11]", "GPT 에서 마지막 위치 출력 logits[:, -1, :] 과 같은 방식"] }] },
    { type: "grid", title: "축(dim)을 따라 줄이기", lead: "같은 x = [[0,1,2,3],[4,5,6,7],[8,9,10,11]]", data: [["x.sum()", "66", "[]"], ["x.sum(dim=0)", "[12, 15, 18, 21]", "[4]"], ["x.sum(dim=1)", "[6, 22, 38]", "[3]"], ["x.float().mean(dim=-1, keepdim=True)", "[[1.5], [5.5], [9.5]]", "[3, 1]"]], colLabels: ["코드", "결과", "모양"], wide: true, fs: 13,
      frames: [{ hlRow: 1, text: ["dim=0: 행 방향으로 접음 → 열마다 합"] }, { hlRow: 3, text: ["keepdim=True 로 축을 남기면 원래 텐서와 바로 연산 가능", "4장 LayerNorm 의 mean·var 계산과 같음"] }] },
    { type: "deriv", title: "행렬 곱 한 칸 손계산", lead: "A = [[1, 2], [3, 4]], B = [[5, 6], [7, 8]]",
      lines: [
        { eq: "C[0][0] = 1·5 + 2·7 = 19", why: "A 의 0행 · B 의 0열" },
        { eq: "C[0][1] = 1·6 + 2·8 = 22", why: "" },
        { eq: "C[1][0] = 3·5 + 4·7 = 43", why: "" },
        { eq: "C[1][1] = 3·6 + 4·8 = 50", why: "" },
        { eq: "A @ B = [[19, 22], [43, 50]]", why: "코드로 확인" }] },

    { type: "grid", title: "unsqueeze 와 squeeze", data: [["x", "[3]", "벡터"], ["x.unsqueeze(0)", "[1, 3]", "배치 축 추가 (생성 함수 입력)"], ["x.unsqueeze(1)", "[3, 1]", "열 벡터"], ["y = torch.zeros(1, 3, 1)", "[1, 3, 1]", ""], ["y.squeeze()", "[3]", "크기 1 축 모두 제거"], ["y.squeeze(0)", "[3, 1]", "지정 축만 제거"]], colLabels: ["코드", "모양", "쓰임"], wide: true, fs: 13,
      frames: [{ hlRow: 1, text: ["5장 text_to_token_ids 가 unsqueeze(0) 으로 배치 축을 붙임"] }, { hlRow: 4, text: ["token_ids_to_text 는 squeeze(0) 으로 다시 뗌"] }] },

    { type: "deriv", title: "모양 오류 읽는 법", lead: "RuntimeError: mat1 and mat2 shapes cannot be multiplied (4x3 and 4x2)",
      lines: [
        { eq: "mat1 = 4×3, mat2 = 4×2", why: "왼쪽의 열(3)과 오른쪽의 행(4)이 달라 곱할 수 없음" },
        { eq: "원인 후보 1: 입력 특징 수가 Linear 입력 크기와 다름", why: "nn.Linear(4, 2) 에 3차원 입력" },
        { eq: "원인 후보 2: 전치를 빠뜨림", why: "x @ W 대신 x @ W.T 가 필요" },
        { eq: "해결: 오류 직전 텐서들의 .shape 를 출력", why: "가장 빠른 디버깅" }] },
    { type: "exercise", id: "A-G", title: "view 와 reshape", q: ["x = torch.arange(6).view(2, 3) 에 x.T.view(6) 을 하면 어떤 오류가 나나요? 해결 방법 두 가지는?"], hint: ["연속(contiguous) 메모리"],
      answer: "전치 텐서는 메모리가 연속이 아니라 view 가 RuntimeError 를 냅니다. 해결: x.T.contiguous().view(6) 또는 x.T.reshape(6). 3장 MultiHeadAttention 의 .contiguous() 가 같은 이유." },
  ],
  "E:2": [
    { type: "flow", title: "연쇄 법칙이 그래프를 따라 흐르는 모습", nodes: [{ t: "L" }, { t: "∂L/∂a" }, { t: "∂L/∂z = ∂L/∂a · ∂a/∂z" }, { t: "∂L/∂w = ∂L/∂z · x" }],
      frames: [0, 1, 2, 3].map((i) => ({ hl: i, text: [["출발점: ∂L/∂L = 1", "BCE 미분: −y/a + (1−y)/(1−a)", "시그모이드 미분 a(1−a) 을 곱하면 a − y 로 정리", "마지막 노드에서 입력 x 를 곱함"][i]] })) },

    { type: "grid", title: "시그모이드와 소프트맥스 값 비교", data: [-2, -1, 0, 1, 2].map((z) => [z, M.r(sig(z), 3), M.r(M.softmax([z, 0])[0], 3)]), colLabels: ["z", "σ(z)", "softmax([z, 0])[0]"], fmt: 3,
      frames: [{ text: ["두 값이 같음: 이진 분류에서 시그모이드 = 클래스 2개 소프트맥스", "그래서 6장은 출력 2개 + cross_entropy 를 써도 됨"] }] },
    { type: "table", title: "손실 함수 고르기", head: ["과제", "출력", "손실 함수"], colW: [3, 4.3, 5],
      rows: [["이진 분류", "로짓 1개", "`F.binary_cross_entropy_with_logits`"], ["다중 분류", "로짓 C개", "`F.cross_entropy` (6장)"], ["다음 토큰 예측", "로짓 V개 × 위치", "`F.cross_entropy` (5·7장)"], ["회귀", "실수", "`F.mse_loss`"]], note: "파이토치 cross_entropy 는 소프트맥스를 내부에 포함하므로 로짓을 그대로 넣습니다." },

    { type: "deriv", title: "requires_grad 와 leaf 텐서", lines: [
      { eq: "w = torch.tensor(2.0, requires_grad=True)", why: "직접 만든 leaf 텐서" },
      { eq: "y = w * 3", why: "중간 결과 (grad_fn=MulBackward)" },
      { eq: "y.backward()", why: "dy/dw = 3" },
      { eq: "w.grad → 3.0, y.grad → None", why: "기울기는 leaf 에만 저장" },
      { eq: "모델 파라미터는 모두 leaf", why: "그래서 optimizer 가 .grad 를 읽을 수 있음" }] },
    { type: "exercise", id: "A-H", title: "그래프 끊기", q: ["훈련 손실을 리스트에 기록할 때 `losses.append(loss)` 대신 `losses.append(loss.item())` 을 써야 하는 이유는?"], hint: ["그래프가 계속 남음"],
      answer: "loss 텐서를 그대로 저장하면 계산 그래프 참조가 남아 메모리가 계속 늘어납니다. .item() 은 파이썬 숫자만 꺼내 그래프와 분리합니다." },
  ],
  "E:3": [
    { type: "grid", title: "장난감 데이터셋 들여다보기 (슬라이드 A.6)", data: [[-1.2, 3.1, 0], [-0.9, 2.9, 0], [-0.5, 2.6, 0], [2.3, -1.1, 1], [2.7, -1.5, 1]], rowLabels: ["0", "1", "2", "3", "4"], colLabels: ["x1", "x2", "레이블"], fmt: 1,
      frames: [{ hl: [[0, 2], [1, 2], [2, 2]], text: ["훈련 샘플 5개, 특징 2개, 클래스 2개"] }, { hl: [[3, 2], [4, 2]], text: ["두 클래스가 좌표상 확실히 떨어져 있음 → 쉽게 100% 달성", "실제 데이터는 이보다 훨씬 어려움"] }] },

    { type: "flow", title: "ToyDataset 클래스 구조", vertical: true, nodes: [{ t: "class ToyDataset(Dataset):" }, { t: "__init__(self, X, y): 특징·레이블 저장" }, { t: "__getitem__(self, index): (X[index], y[index]) 반환" }, { t: "__len__(self): 샘플 수 반환" }],
      frames: [{ hl: 2, h: "핵심", text: ["인덱스 하나 → 샘플 하나", "2장 GPTDatasetV1 은 (입력 토큰, 타깃 토큰) 반환"] }] },
    { type: "exercise", id: "A-K", title: "drop_last 효과", q: ["샘플 5개, batch_size=2 일 때 drop_last=True 와 False 의 배치 수와 마지막 배치 크기는?"], hint: ["5 = 2+2+1"],
      answer: "False: 3배치 (2, 2, 1). True: 2배치 (2, 2) — 크기 1 배치는 버림. 작은 배치는 기울기가 튀어 훈련을 불안정하게 만들 수 있어 버리기도 함." },
    { type: "bullets", title: "DataLoader 의 num_workers", bullets: ["0: 메인 프로세스가 데이터 준비 (가장 단순, 이 과목 기본)", "2 이상: 별도 프로세스가 미리 배치를 준비 → GPU 훈련에서 대기 시간 감소", "노트북·작은 데이터에서는 오히려 느려질 수 있음", "윈도·주피터에서 0 이 아닌 값은 오류가 나기도 함", "데이터 증강·디스크 읽기가 무거울 때 효과가 큼"] },
  ],
  "E:4": [
    { type: "grid", title: "훈련 로그 읽기 (슬라이드 A.7 예)", data: [[1, 0, 0.75], [1, 1, 0.65], [1, 2, 0.42], [2, 0, 0.05], [2, 1, 0.13], [2, 2, 0.00]], colLabels: ["에포크", "배치", "손실"], fmt: 2,
      frames: [{ text: ["손실이 배치마다 들쭉날쭉하지만 전체적으로 감소", "작은 데이터라 2 에포크 만에 거의 0", "값은 시드·버전에 따라 조금 다름"] }] },

    { type: "grid", title: "예측과 정확도 손계산 (훈련 후 예)", data: [[2.9, -3.0, 0, 0], [2.6, -2.7, 0, 0], [2.1, -2.2, 0, 0], [-2.4, 2.4, 1, 1], [-2.9, 2.9, 1, 1]], colLabels: ["로짓0", "로짓1", "argmax", "정답"], rowLabels: ["0", "1", "2", "3", "4"], fmt: 1,
      frames: [{ hlCol: 2, text: ["argmax(dim=1) 로 예측 클래스", "정답과 모두 같음 → 정확도 5/5 = 100%", "로짓 값은 설명용 예시"] }] },
    { type: "bullets", title: "재현성 체크리스트", bullets: ["`torch.manual_seed(123)` — 모델 초기화, 드롭아웃, shuffle 에 영향", "넘파이·파이썬 random 도 쓰면 각각 시드 고정", "GPU 결정적 연산: `torch.use_deterministic_algorithms(True)` (느려질 수 있음)", "파이토치 버전이 다르면 같은 시드라도 값이 다를 수 있음", "실험 기록에 시드·버전·장치를 함께 적기"] },

    { type: "bullets", title: "훈련 루프에 자주 추가하는 것", bullets: ["검증 손실 기록과 그래프 (5장)", "최고 성능 모델 저장 (조기 종료)", "학습률 스케줄러 (부록 D)", "그레이디언트 클리핑 (부록 D)", "진행 표시줄 tqdm, 시간 측정"] },
    { type: "exercise", id: "A-I", title: "정확도 함수 작성", q: ["모델과 DataLoader 를 받아 정확도를 반환하는 compute_accuracy 를 직접 작성하세요. 6장의 calc_accuracy_loader 와 무엇이 같은가요?"], hint: ["argmax, ==, sum"],
      answer: "model.eval(); correct=0; total=0; with torch.no_grad(): for x,y in loader: pred=model(x).argmax(dim=1); correct+=(pred==y).sum().item(); total+=len(y); return correct/total. 6장은 같은 방식에서 마지막 토큰 위치 출력을 쓴다는 점만 다름." },
  ],
  "E:5": [
    { type: "table", title: "혼합 정밀도(mixed precision) 개요", head: ["항목", "float32", "bfloat16 / float16"], colW: [3, 4.6, 4.7],
      rows: [["메모리", "기준", "절반"], ["속도 (최신 GPU)", "기준", "더 빠름"], ["수치 범위", "넓음", "bf16 넓음 / fp16 좁음"], ["사용", "기본 훈련", "`torch.autocast` 로 자동 적용"]], note: "이 과목 실습은 float32 로 충분합니다. 큰 모델을 다룰 때 고려하세요." },

    { type: "flow", title: "GPU 로 옮겨 훈련하기", nodes: [{ t: "device 정하기" }, { t: "model = model.to(device)" }, { t: "x, y = x.to(device), y.to(device)" }, { t: "나머지 코드는 그대로" }],
      frames: [{ hl: 1, text: ["모델은 한 번만 옮김"] }, { hl: 2, text: ["배치는 매 반복마다 옮김", "7장은 collate 함수 안에서 옮김"] }] },
    { type: "bullets", title: "여러 GPU 로 훈련하기 (개요)", bullets: ["데이터 병렬(DDP): GPU 마다 모델 복사본, 배치를 나눠 계산 후 기울기 평균", "`torchrun --nproc_per_node=2 script.py` 로 실행", "DistributedSampler 로 GPU 마다 다른 데이터 조각", "모델 병렬: 모델이 GPU 하나에 안 들어갈 때 층을 나눔", "부록 A 보너스 스크립트 `DDP-script.py` 참고"] },
    { type: "exercise", id: "A-J", title: "GPU 속도 비교 실험", q: ["Colab 에서 크기 1000, 2000, 4000 정사각 행렬 곱을 CPU 와 GPU 로 각각 10번 실행해 평균 시간을 표로 만드세요."], hint: ["torch.cuda.synchronize() 로 정확히 측정"],
      answer: "평가: GPU 측정 시 synchronize 사용, 워밍업 실행 제외, 크기가 커질수록 GPU 이득이 커지는 경향을 설명하면 우수." },

    { type: "flow", title: "부록 A 다음에 갈 곳", nodes: [{ t: "2장 텍스트 데이터" }, { t: "3장 어텐션" }, { t: "4장 GPT" }, { t: "5장 훈련" }],
      frames: [0, 1, 2, 3].map((i) => ({ hl: i, text: [["Dataset·DataLoader 패턴 재사용"], ["nn.Module, 행렬 곱, 브로드캐스팅"], ["nn.Sequential, LayerNorm, 파라미터 세기"], ["훈련 루프, 저장, GPU"]][i] })) },
    { type: "exercise", id: "A-N", title: "부록 A 자기 점검", q: ["① requires_grad 의 의미 ② zero_grad 가 필요한 이유 ③ view 와 reshape 차이 ④ DataLoader 의 shuffle 을 검증 로더에서 끄는 이유 를 한 줄씩 답하세요."], hint: ["부록 A 치트시트"],
      answer: "① 해당 텐서의 기울기를 추적 ② 기울기가 누적되므로 매 스텝 초기화 ③ view 는 연속 메모리 필요, reshape 는 필요 시 복사 ④ 평가 결과를 매번 같게, 섞을 이유가 없음" },

    { type: "flow", title: "부록 A 실습 체크", nodes: [{ t: "텐서 연산" }, { t: "자동 미분" }, { t: "MLP 훈련" }, { t: "저장·GPU" }],
      frames: [{ hl: 1, text: ["손계산 기울기와 autograd 결과 비교"] }, { hl: 3, text: ["CPU·GPU 시간 측정표 완성"] }] },
  ],
  end: [

    { type: "flow", title: "부록 A 전체 흐름 복습", nodes: [{ t: "텐서" }, { t: "자동 미분" }, { t: "nn.Module" }, { t: "DataLoader" }, { t: "훈련 루프" }, { t: "저장·GPU" }],
      frames: [0, 1, 2, 3, 4, 5].map((i) => ({ hl: i, text: [["다차원 배열과 모양 다루기", "연쇄 법칙의 자동화", "파라미터를 가진 계산 단위", "샘플을 배치로", "zero_grad → backward → step", "결과 보존과 가속"][i]] })) },
    { type: "exercise", id: "A-L", title: "개념 확인 퀴즈", q: ["① model.eval() 이 바꾸는 것 두 가지 ② torch.no_grad() 의 효과 ③ state_dict 에 들어 있는 것 ④ cross_entropy 에 로짓을 그대로 넣는 이유 를 한 줄씩 답하세요."], hint: ["드롭아웃, 배치 정규화"],
      answer: "① 드롭아웃 끄기, 배치 정규화가 이동 평균 사용(이 과목 모델엔 BN 없음) ② 계산 그래프를 만들지 않아 메모리·속도 절약 ③ 파라미터와 버퍼의 이름→텐서 사전 ④ 내부에서 log-softmax 를 안정적으로 계산하기 때문" },
    { type: "table", title: "부록 A 치트시트", head: ["하고 싶은 일", "코드"], colW: [4, 8.3],
      rows: [["텐서 만들기", "`torch.tensor([...])`, `torch.zeros(…)`, `torch.rand(…)`"], ["모양 확인·변경", "`.shape`, `.view`, `.transpose`"], ["기울기 계산", "`loss.backward()`, `.grad`"], ["모델 정의", "`class M(nn.Module)`"], ["배치 만들기", "`DataLoader(ds, batch_size, shuffle)`"], ["훈련 한 스텝", "`zero_grad → backward → step`"], ["저장", "`torch.save(model.state_dict(), p)`"]] },

    { type: "exercise", id: "A-M", title: "종합: 손글씨 숫자 분류 미니 프로젝트", level: "과제", q: ["torchvision 의 MNIST 데이터로 784 → 128 → 10 MLP 를 훈련해 테스트 정확도 95% 이상을 달성하세요.", "훈련 곡선, 하이퍼파라미터, CPU/GPU 시간을 보고서로 제출하세요."], hint: ["transforms.ToTensor, x.view(-1, 784)", "Adam, lr=1e-3, 3~5 에포크"],
      answer: "평가: 데이터 로더 구성, 모양 변환, 훈련 루프의 정확성(zero_grad·eval·no_grad), 결과 해석. 일반적으로 몇 에포크 안에 97% 안팎 달성." },
    { type: "exercise", id: "A-F", title: "종합: XOR 문제", level: "종합", q: ["입력 (0,0),(0,1),(1,0),(1,1) → 출력 0,1,1,0 인 XOR 을 2층 MLP 로 학습시키세요.", "은닉층이 없는 모델로는 왜 풀 수 없는지 설명하세요."], hint: ["은닉 4, ReLU, 1,000 에포크"],
      answer: "은닉층 + 비선형이 있으면 100% 정확도 달성 가능. 은닉층 없는 선형 모델은 직선 하나로만 구분하므로 XOR(대각선 배치)을 분리할 수 없음." },
  ],
};
