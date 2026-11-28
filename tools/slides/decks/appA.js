module.exports = {
  title: "부록 A 파이토치 소개", short: "부록 A 파이토치 기초",
  slides: [
    { type: "cover", kicker: "APPENDIX A · 실습 워크북", title: "파이토치 소개\n(PyTorch 기초)", subtitle: "텐서, 자동 미분, nn.Module, Dataset/DataLoader, 훈련 루프, GPU와 다중 GPU 훈련까지 본문 실습에 필요한 파이토치 기초를 다집니다", meta: "교재: 부록 A (A.1~A.9)  |  노트북: AppendixA/01_main-chapter-code/code-part1.ipynb, code-part2.ipynb  |  소요: 4시간  |  2장 이전 또는 병행 권장", chips: ["텐서", "autograd", "nn.Module", "DataLoader", "GPU"], hi: 0 },
    { type: "cards", title: "학습 목표", tag: { text: "목표", kind: "concept" }, cards: [
      { h: "텐서 다루기", t: "텐서 생성·자료형·모양 변경·행렬 곱을 자유롭게 사용한다" },
      { h: "자동 미분", t: "계산 그래프와 `backward()`, `requires_grad` 의 의미를 설명한다" },
      { h: "모델과 데이터", t: "`nn.Module` 로 다층 신경망을, `Dataset`/`DataLoader` 로 배치 파이프라인을 만든다" },
      { h: "훈련과 GPU", t: "표준 훈련 루프를 작성하고, 모델 저장·로드와 GPU 훈련을 수행한다" },
    ] },
    { type: "table", title: "부록 A가 본문 어디에 쓰이나", head: ["부록 A 절", "핵심 개념", "본문에서 쓰이는 곳"], colW: [2.3, 4.2, 5.6], rows: [
      ["A.2 텐서", "모양, 자료형, `@`, `.T`, `view`", "모든 장 (특히 3장 멀티 헤드 어텐션의 view/transpose)"],
      ["A.3~A.4 자동 미분", "계산 그래프, `backward()`", "4장 숏컷 연결 그레이디언트 실험, 5장 훈련"],
      ["A.5 신경망", "`nn.Module`, `nn.Sequential`, 파라미터 수", "4장 GPTModel 구조, 파라미터 계산"],
      ["A.6 데이터 로더", "`Dataset`, `DataLoader`, `drop_last`", "2장 GPTDatasetV1, 6장 SpamDataset, 7장 collate"],
      ["A.7 훈련 루프", "zero_grad → backward → step", "5·6·7장 train 함수"],
      ["A.8 저장·로드", "`state_dict`", "5장 체크포인트, 6·7장 모델 저장"],
      ["A.9 GPU", "`.to(device)`, DDP", "5~7장 훈련 속도, 대규모 훈련 이해"],
    ] },

    { type: "section", num: "1", title: "파이토치와 텐서", desc: "A.1 ~ A.2절 · 설치 확인, 텐서 생성, 자료형, 주요 연산" },
    { type: "cards", title: "A.1 파이토치의 세 가지 핵심 구성 요소", cols: 3, cards: [
      { h: "텐서 라이브러리", t: ["넘파이와 비슷한 다차원 배열", "**GPU 가속** 지원"] },
      { h: "자동 미분 엔진", t: ["autograd", "그레이디언트를 자동 계산 → 역전파"] },
      { h: "딥러닝 라이브러리", t: ["`nn.Module`, 손실 함수, 옵티마이저", "사전 정의된 층 (Linear, Embedding, Dropout...)"] },
    ], lead: "설치 확인: `python -c \"import torch; print(torch.__version__, torch.cuda.is_available())\"` (0장 환경 점검과 동일)" },
    { type: "codeout", title: "A.2.1 스칼라, 벡터, 행렬, 텐서", file: "code-part1.ipynb", code:
`import torch
import numpy as np

tensor0d = torch.tensor(1)                 # 0D 스칼라
tensor1d = torch.tensor([1, 2, 3])         # 1D 벡터
tensor2d = torch.tensor([[1, 2],
                         [3, 4]])          # 2D 행렬
tensor3d_1 = torch.tensor([[[1, 2], [3, 4]],
                           [[5, 6], [7, 8]]])  # 3D

ary3d = np.array([[[1, 2], [3, 4]],
                  [[5, 6], [7, 8]]])
tensor3d_2 = torch.tensor(ary3d)      # 복사
tensor3d_3 = torch.from_numpy(ary3d)  # 메모리 공유

ary3d[0, 0, 0] = 999
print(tensor3d_2)   # 그대로
print(tensor3d_3)   # 바뀜!`, out:
`tensor([[[1, 2],
         [3, 4]],
        [[5, 6],
         [7, 8]]])

tensor([[[999,   2],
         [  3,   4]],
        [[  5,   6],
         [  7,   8]]])`, check: "`torch.from_numpy` 는 넘파이 배열과 **메모리를 공유**합니다. 원본을 바꾸면 텐서도 바뀝니다. 독립 복사가 필요하면 `torch.tensor` 를 쓰세요." },
    { type: "codeout", title: "A.2.2~A.2.3 자료형과 주요 연산", file: "code-part1.ipynb", code:
`tensor1d = torch.tensor([1, 2, 3])
print(tensor1d.dtype)                  # 정수 → int64
floatvec = torch.tensor([1.0, 2.0, 3.0])
print(floatvec.dtype)                  # 실수 → float32
floatvec = tensor1d.to(torch.float32)  # 변환

tensor2d = torch.tensor([[1, 2, 3],
                         [4, 5, 6]])
print(tensor2d.shape)
print(tensor2d.reshape(3, 2))
print(tensor2d.view(3, 2))
print(tensor2d.T)
print(tensor2d.matmul(tensor2d.T))
print(tensor2d @ tensor2d.T)`, out:
`torch.int64
torch.float32

torch.Size([2, 3])
tensor([[1, 2], [3, 4], [5, 6]])   reshape
tensor([[1, 2], [3, 4], [5, 6]])   view
tensor([[1, 4], [2, 5], [3, 6]])   .T
tensor([[14, 32],
        [32, 77]])                 matmul
tensor([[14, 32],
        [32, 77]])                 @`, check: "**float32** 가 딥러닝의 기본입니다(정밀도와 속도 균형). `view` 는 메모리가 연속일 때만 동작하고, `reshape` 은 필요하면 복사합니다 — 3장에서 `contiguous().view()` 를 쓴 이유입니다." },
    { type: "lab", id: "A-1", title: "텐서 조작 드릴 10문제", goal: "본문 코드에 자주 나오는 텐서 연산을 손에 익힌다",
      steps: ["`x = torch.arange(24)` 를 `(2, 3, 4)` 로 변형", "마지막 두 축을 전치해 `(2, 4, 3)` 만들기 (`transpose(1, 2)`)", "전치한 텐서에 `view(2, 12)` 시도 → 오류 메시지 기록 → `contiguous()` 로 해결", "`x.unsqueeze(0)`, `x.squeeze()` 로 차원 추가·제거 후 shape 출력", "`(2, 3, 4) @ (2, 4, 5)` 배치 행렬 곱 결과 크기 예측 후 확인", "`(8, 4, 256) + (4, 256)` 브로드캐스팅 결과 크기 확인", "`torch.tril(torch.ones(4, 4))` 와 `torch.triu(..., diagonal=1)` 출력 비교", "`x.mean(dim=-1, keepdim=True)` 와 `keepdim=False` 크기 비교", "`torch.cat` 과 `torch.stack` 차이를 같은 두 텐서로 확인", "`torch.topk`, `torch.argmax` 로 최댓값 위치 찾기"],
      check: ["10문항 모두 실행 결과 기록", "각 연산이 본문 몇 장에서 쓰이는지 메모", "오류 메시지와 해결법 기록"],
      submit: "`labA-1.ipynb`",
      answer: "3번 오류: 'view size is not compatible with input tensor's size and stride'. 5번: (2,3,5). 6번: (8,4,256). 9번: cat은 기존 축으로 이어 붙임(차원 수 유지), stack은 새 축 생성. 사용처: transpose/view 3장, unsqueeze 4·5장, tril/triu 3장, keepdim 4장 LayerNorm, cat 4장 생성, stack 2·7장, topk 5장." },

    { type: "section", num: "2", title: "계산 그래프와 자동 미분", desc: "A.3 ~ A.4절 · 순전파 계산 그래프, grad, backward" },
    { type: "codeout", title: "A.3 계산 그래프로 보는 로지스틱 회귀", desc: "입력 x1, 가중치 w1, 편향 b로 로지스틱 회귀의 순전파와 손실을 계산합니다.", file: "code-part1.ipynb", code:
`import torch.nn.functional as F

y = torch.tensor([1.0])   # 정답 레이블
x1 = torch.tensor([1.1])  # 입력 특성
w1 = torch.tensor([2.2])  # 가중치
b = torch.tensor([0.0])   # 편향

z = x1 * w1 + b           # 선형 결합
a = torch.sigmoid(z)      # 활성화 & 출력

loss = F.binary_cross_entropy(a, y)
print(loss)`, out:
`tensor(0.0852)

계산 그래프:
x1 ─┐
    ├─(×)─ u ─(+)─ z ─(σ)─ a ─(BCE)─ loss
w1 ─┘           │                │
            b ──┘           y ───┘`, check: "파이토치는 연산을 실행하면서 **계산 그래프**를 자동으로 기록합니다. 역전파 시 이 그래프를 거꾸로 따라가며 연쇄 법칙으로 그레이디언트를 계산합니다." },
    { type: "codeout", title: "A.4 자동 미분: grad와 backward", file: "code-part1.ipynb", code:
`from torch.autograd import grad

w1 = torch.tensor([2.2], requires_grad=True)
b = torch.tensor([0.0], requires_grad=True)

z = x1 * w1 + b
a = torch.sigmoid(z)
loss = F.binary_cross_entropy(a, y)

# 방법 1: grad 함수로 직접 계산
grad_L_w1 = grad(loss, w1, retain_graph=True)
grad_L_b = grad(loss, b, retain_graph=True)
print(grad_L_w1)
print(grad_L_b)

# 방법 2: backward (실전에서 사용)
loss.backward()
print(w1.grad)
print(b.grad)`, out:
`(tensor([-0.0898]),)
(tensor([-0.0817]),)

tensor([-0.0898])
tensor([-0.0817])`, check: "`requires_grad=True` 인 텐서만 그레이디언트가 계산됩니다. `backward()` 는 결과를 `.grad` 에 **누적**하므로, 훈련 루프에서 매번 `optimizer.zero_grad()` 가 필요합니다." },
    { type: "lab", id: "A-2", title: "자동 미분을 손으로 검증하기", goal: "연쇄 법칙으로 직접 구한 도함수가 autograd 결과와 같음을 확인한다",
      steps: ["BCE + 시그모이드의 도함수가 `∂L/∂z = a − y` 임을 이용", "`∂L/∂w1 = (a − y) · x1`, `∂L/∂b = (a − y)` 를 손(또는 파이썬 계산)으로 구하기", "autograd 결과(-0.0898, -0.0817)와 비교", "`loss.backward()` 를 두 번 호출하면 `.grad` 가 어떻게 되는지 확인 (`retain_graph=True` 필요)", "`with torch.no_grad():` 안에서 같은 계산을 하면 `loss.requires_grad` 가 무엇인지 확인"],
      check: ["수식 결과와 autograd 일치", "두 번 backward 시 그레이디언트가 2배로 누적됨을 관찰", "no_grad 안에서는 그래프가 만들어지지 않음을 확인"],
      submit: "계산 과정 + 코드",
      answer: "a = sigmoid(2.42) ≈ 0.9183, a−y = −0.0817 → ∂L/∂b = −0.0817, ∂L/∂w1 = −0.0817×1.1 = −0.0898. 누적: 두 번째 backward 후 −0.1796, −0.1634. no_grad 안에서는 requires_grad=False → 평가·생성 시 메모리 절약 (5장 generate)." },

    { type: "section", num: "3", title: "다층 신경망과 데이터 로더", desc: "A.5 ~ A.6절 · nn.Module, 파라미터, Dataset, DataLoader" },
    { type: "code", title: "A.5 nn.Module로 다층 신경망 만들기", file: "code-part1.ipynb", code:
`class NeuralNetwork(torch.nn.Module):
    def __init__(self, num_inputs, num_outputs):
        super().__init__()
        self.layers = torch.nn.Sequential(
            # 1st hidden layer
            torch.nn.Linear(num_inputs, 30),
            torch.nn.ReLU(),
            # 2nd hidden layer
            torch.nn.Linear(30, 20),
            torch.nn.ReLU(),
            # output layer
            torch.nn.Linear(20, num_outputs),
        )

    def forward(self, x):
        logits = self.layers(x)
        return logits

model = NeuralNetwork(50, 3)
print(model)
num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("Total number of trainable model parameters:", num_params)   # 2213
print(model.layers[0].weight.shape)                                 # torch.Size([30, 50])`, points: [
      "`__init__`: 층 정의 / `forward`: 데이터 흐름 정의",
      "`backward` 는 직접 구현하지 않음 → autograd가 자동 처리",
      "출력은 소프트맥스 전의 **로짓** (손실 함수가 내부에서 처리)",
      "파라미터 수: 50×30+30 + 30×20+20 + 20×3+3 = **2,213**",
      "`Linear` 가중치는 **(out, in)** 모양으로 저장 → 5장 GPT-2 로드 시 전치가 필요했던 이유",
    ] },
    { type: "codeout", title: "A.5 초기화, 순전파, 추론 모드", file: "code-part1.ipynb", code:
`torch.manual_seed(123)
model = NeuralNetwork(50, 3)
print(model.layers[0].weight)

torch.manual_seed(123)
X = torch.rand((1, 50))
out = model(X)
print(out)

with torch.no_grad():
    out = model(X)
print(out)

with torch.no_grad():
    out = torch.softmax(model(X), dim=1)
print(out)`, out:
`Parameter containing:
tensor([[-0.0577, 0.0047, -0.0702, ...],
        ...], requires_grad=True)

tensor([[-0.1262, 0.1080, -0.1792]],
       grad_fn=<AddmmBackward0>)

tensor([[-0.1262, 0.1080, -0.1792]])

tensor([[0.3113, 0.3934, 0.2952]])`, check: "`grad_fn=<AddmmBackward0>` 은 행렬 곱(mm) + 덧셈(Add)으로 만들어진 텐서라는 기록입니다. 추론만 할 때는 `torch.no_grad()` 로 그래프 생성을 생략합니다." },
    { type: "code", title: "A.6 Dataset과 DataLoader", file: "code-part1.ipynb", code:
`X_train = torch.tensor([[-1.2, 3.1], [-0.9, 2.9], [-0.5, 2.6],
                        [2.3, -1.1], [2.7, -1.5]])
y_train = torch.tensor([0, 0, 0, 1, 1])
X_test = torch.tensor([[-0.8, 2.8], [2.6, -1.6]])
y_test = torch.tensor([0, 1])

from torch.utils.data import Dataset, DataLoader

class ToyDataset(Dataset):
    def __init__(self, X, y):
        self.features = X
        self.labels = y
    def __getitem__(self, index):
        one_x = self.features[index]
        one_y = self.labels[index]
        return one_x, one_y
    def __len__(self):
        return self.labels.shape[0]

train_ds = ToyDataset(X_train, y_train)
test_ds = ToyDataset(X_test, y_test)

torch.manual_seed(123)
train_loader = DataLoader(dataset=train_ds, batch_size=2, shuffle=True,
                          num_workers=0, drop_last=True)
test_loader = DataLoader(dataset=test_ds, batch_size=2, shuffle=False, num_workers=0)

for idx, (x, y) in enumerate(train_loader):
    print(f"Batch {idx+1}:", x, y)`, points: [
      "`Dataset`: **샘플 하나**를 꺼내는 방법 정의 (`__getitem__`, `__len__`)",
      "`DataLoader`: 샘플을 **배치로 묶고 섞고 병렬 로딩**",
      "5개 샘플, batch 2 → `drop_last=False` 면 마지막 배치 크기 1",
      "`drop_last=True` → 2개 배치만 (크기가 작은 마지막 배치는 훈련을 불안정하게 함)",
      "`num_workers>0`: 별도 프로세스로 로딩 (대용량에서 GPU 대기 시간 감소)",
    ] },

    { type: "section", num: "4", title: "훈련 루프와 모델 저장", desc: "A.7 ~ A.8절 · 표준 훈련 루프, 정확도, state_dict" },
    { type: "codeout", title: "A.7 전형적인 훈련 루프", file: "code-part1.ipynb", code:
`import torch.nn.functional as F
torch.manual_seed(123)
model = NeuralNetwork(num_inputs=2, num_outputs=2)
optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
num_epochs = 3

for epoch in range(num_epochs):
    model.train()
    for batch_idx, (features, labels) in enumerate(train_loader):
        logits = model(features)
        loss = F.cross_entropy(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"Epoch: {epoch+1:03d}/{num_epochs:03d}"
              f" | Batch {batch_idx:03d}/{len(train_loader):03d}"
              f" | Train/Val Loss: {loss:.2f}")
    model.eval()`, out:
`Epoch: 001/003 | Batch 000/002 | Loss: 0.75
Epoch: 001/003 | Batch 001/002 | Loss: 0.65
Epoch: 002/003 | Batch 000/002 | Loss: 0.44
Epoch: 002/003 | Batch 001/002 | Loss: 0.13
Epoch: 003/003 | Batch 000/002 | Loss: 0.03
Epoch: 003/003 | Batch 001/002 | Loss: 0.00`, check: "이 5줄(forward → loss → zero_grad → backward → step)이 **5·6·7장 훈련 함수의 핵심과 정확히 같습니다**. 본문 장에서는 평가·로그만 추가되었을 뿐입니다." },
    { type: "code", title: "A.7~A.8 정확도 계산과 저장·로드", file: "code-part1.ipynb", code:
`model.eval()
with torch.no_grad():
    outputs = model(X_train)
torch.set_printoptions(sci_mode=False)
probas = torch.softmax(outputs, dim=1)
predictions = torch.argmax(probas, dim=1)        # tensor([0, 0, 0, 1, 1])

def compute_accuracy(model, dataloader):
    model = model.eval()
    correct = 0.0
    total_examples = 0
    for idx, (features, labels) in enumerate(dataloader):
        with torch.no_grad():
            logits = model(features)
        predictions = torch.argmax(logits, dim=1)
        compare = labels == predictions
        correct += torch.sum(compare)
        total_examples += len(compare)
    return (correct / total_examples).item()

print(compute_accuracy(model, train_loader))    # 1.0
print(compute_accuracy(model, test_loader))     # 1.0

torch.save(model.state_dict(), "model.pth")
model = NeuralNetwork(2, 2)   # 원래 모델과 구조가 정확히 같아야 함
model.load_state_dict(torch.load("model.pth", weights_only=True))`, points: [
      "argmax는 로짓에 바로 적용해도 결과가 같음 (소프트맥스는 순서 보존)",
      "6장 `calc_accuracy_loader` 의 원형",
      "`state_dict` 저장 → 구조를 먼저 만든 뒤 로드",
      "`weights_only=True`: 신뢰할 수 없는 파일의 코드 실행 방지",
    ] },
    { type: "lab", id: "A-3", title: "2차원 분류기 훈련과 결정 경계 그리기", goal: "부록 A의 모든 요소를 사용해 새로운 데이터셋으로 분류기를 처음부터 훈련한다",
      steps: ["`sklearn.datasets.make_moons(n_samples=500, noise=0.2, random_state=0)` 로 데이터 생성 (없으면 `uv pip install scikit-learn`)", "80/20 분할 → `ToyDataset`, `DataLoader(batch_size=32)` 구성", "`NeuralNetwork(2, 2)` 를 SGD lr=0.1, 50 에포크 훈련 (에포크마다 평균 손실 기록)", "`torch.optim.AdamW(lr=0.01)` 로 바꿔 같은 실험 → 손실 곡선 비교", "격자점 `torch.meshgrid` 로 결정 경계를 `plt.contourf` 로 시각화", "훈련·테스트 정확도와 최종 모델 `moons.pth` 저장"],
      check: ["테스트 정확도 95% 이상", "SGD vs AdamW 손실 곡선 비교 그래프", "결정 경계 그림"],
      submit: "노트북 + 그림 2장",
      answer: "moons 데이터는 비선형이라 은닉층(ReLU)이 필수. AdamW가 보통 더 빠르게 수렴. meshgrid: xx, yy = torch.meshgrid(torch.linspace(-2,3,200), torch.linspace(-1.5,2,200), indexing='xy'); grid = torch.stack([xx.ravel(), yy.ravel()], 1)." },

    { type: "section", num: "5", title: "GPU로 훈련 성능 최적화", desc: "A.9절 · 장치 이동, 단일 GPU 훈련, 다중 GPU(DDP)" },
    { type: "code", title: "A.9.1~A.9.2 GPU 연산과 단일 GPU 훈련", file: "code-part2.ipynb", code:
`print(torch.cuda.is_available())

if torch.cuda.is_available():        # GPU가 없는 PC에서는 이 블록을 건너뜀
    tensor_1 = torch.tensor([1., 2., 3.]).to("cuda")
    tensor_2 = torch.tensor([4., 5., 6.]).to("cuda")
    print(tensor_1 + tensor_2)      # tensor([5., 7., 9.], device='cuda:0')
    tensor_1 = tensor_1.to("cpu")
    # print(tensor_1 + tensor_2)    # RuntimeError: 서로 다른 장치

# 단일 GPU 훈련: 3줄만 추가
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # NEW
model = NeuralNetwork(num_inputs=2, num_outputs=2)
model = model.to(device)                                                # NEW
optimizer = torch.optim.SGD(model.parameters(), lr=0.5)

for epoch in range(num_epochs):
    model.train()
    for batch_idx, (features, labels) in enumerate(train_loader):
        features, labels = features.to(device), labels.to(device)       # NEW
        logits = model(features)
        loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()`, points: [
      "**모델과 데이터가 같은 장치**에 있어야 연산 가능",
      "모델은 한 번 `.to(device)`, 데이터는 배치마다 `.to(device)`",
      "애플 실리콘: `torch.backends.mps.is_available()` → `\"mps\"`",
      "작은 모델·데이터에서는 GPU가 오히려 느릴 수 있음 (데이터 이동 오버헤드)",
      "5~7장 코드의 `device = ...` 패턴이 바로 이것",
    ] },
    { type: "steps", title: "A.9.3 다중 GPU 훈련: DDP 개념", steps: [
      { h: "프로세스 생성", t: ["GPU마다 프로세스 1개", "`torchrun` 또는 `mp.spawn`"] },
      { h: "모델 복제", t: ["각 GPU에 같은 모델 복사", "`DistributedDataParallel(model)`"] },
      { h: "데이터 분할", t: ["`DistributedSampler`", "GPU마다 다른 미니배치"] },
      { h: "그레이디언트 동기화", t: ["backward 시 모든 GPU의 그레이디언트 평균", "all-reduce"] },
      { h: "동일한 갱신", t: ["모든 복제본이 같은 가중치 유지"] },
    ], foot: "실행 예: `torchrun --nproc_per_node=2 DDP-script-torchrun.py` (저장소 appendix-A 폴더). DDP는 주피터 노트북이 아닌 **파이썬 스크립트**로 실행해야 합니다." },
    { type: "code", lang: "bash", title: "A.9.3 DDP 스크립트 실행해 보기", code:
`(.venv) $ cd ~/llm/llm-from-scratch-workbook/AppendixA/01_main-chapter-code
(.venv) $ ls
DDP-script-torchrun.py  DDP-script.py  README.md  code-part1.ipynb ...

# GPU 개수 확인
(.venv) $ python -c "import torch; print(torch.cuda.device_count())"

# GPU 1개여도 실행 가능 (프로세스 1개)
(.venv) $ torchrun --nproc_per_node=1 DDP-script-torchrun.py

# GPU 2개 이상인 서버/클라우드에서
(.venv) $ torchrun --nproc_per_node=2 DDP-script-torchrun.py

# 특정 GPU만 사용
(.venv) $ CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 DDP-script-torchrun.py`, points: [
      "WSL2 + 단일 GPU에서는 개념 확인 수준으로만 실행",
      "Windows 네이티브에서는 NCCL 백엔드를 쓸 수 없어 WSL2/리눅스 권장",
      "출력에서 각 rank(GPU)가 서로 다른 배치를 처리하는지 확인",
      "GPU가 없으면 이 슬라이드는 읽기만 하고 넘어갑니다",
    ] },
    { type: "lab", id: "A-4", title: "CPU vs GPU 훈련 속도 교차점 찾기", goal: "모델·배치 크기에 따라 GPU가 유리해지는 지점을 실험으로 찾는다",
      steps: ["`NeuralNetwork` 를 은닉층 크기 `h` 를 인자로 받도록 수정 (30, 20 → h, h)", "h ∈ {16, 256, 2048}, batch ∈ {8, 256} 조합 6개를 만든다", "무작위 데이터 10,000개로 1 에포크 훈련 시간을 CPU·GPU에서 각각 측정 (`torch.cuda.synchronize()` 사용)", "결과를 표로 정리하고 GPU 속도 향상 배율 계산", "Colab T4 또는 로컬 GPU 중 하나에서 수행 (GPU 없는 학생은 Colab)"],
      check: ["6개 조합 × 2장치 시간 표", "작은 모델에서는 GPU 이점이 작거나 없음을 확인", "큰 모델·큰 배치에서 큰 속도 향상"],
      submit: "시간 표 + 해석",
      answer: "작은 h·작은 batch에서는 커널 실행·데이터 전송 오버헤드 때문에 GPU가 느리거나 비슷. h=2048, batch=256에서 수십 배 향상이 흔함 → LLM이 GPU를 필요로 하는 이유." },
    { type: "trouble", rows: [
      ["`RuntimeError: Expected all tensors to be on the same device`", "모델/데이터 장치 불일치", "모델·입력·레이블 모두 `.to(device)`"],
      ["`RuntimeError: Trying to backward through the graph a second time`", "그래프를 재사용해 backward 두 번", "`retain_graph=True` 또는 순전파 다시 수행"],
      ["손실이 줄지 않음", "`zero_grad` 누락으로 그레이디언트 누적", "루프마다 `optimizer.zero_grad()`"],
      ["`expected scalar type Long but found Float`", "cross_entropy 레이블이 실수형", "레이블을 `torch.long` 으로"],
      ["`AttributeError: ... has no attribute 'parameters'`", "nn.Module 상속 누락 / super().__init__() 누락", "`class X(nn.Module)` + `super().__init__()`"],
      ["DDP 실행 시 멈춤/오류", "노트북에서 실행, 포트 충돌", "스크립트로 `torchrun` 실행, `MASTER_PORT` 변경"],
    ] },
    { type: "quiz", qs: [
      { q: "`torch.tensor(arr)` 와 `torch.from_numpy(arr)` 의 차이는?", a: "tensor는 복사, from_numpy는 메모리 공유(원본 변경이 반영됨)" },
      { q: "`loss.backward()` 후 `.grad` 를 초기화하지 않으면?", a: "다음 backward 결과가 기존 값에 누적되어 잘못된 방향으로 갱신됨" },
      { q: "`NeuralNetwork(50, 3)` 의 파라미터가 2,213개인 계산은?", a: "50·30+30 + 30·20+20 + 20·3+3 = 1530+620+63 = 2213" },
      { q: "`drop_last=True` 를 쓰는 이유는?", a: "크기가 작은 마지막 배치가 그레이디언트 추정을 불안정하게 만드는 것을 방지" },
      { q: "추론 시 `torch.no_grad()` 를 쓰는 이유는?", a: "계산 그래프를 만들지 않아 메모리 사용과 연산을 줄이기 위해" },
      { q: "DDP에서 각 GPU의 모델 가중치가 항상 같게 유지되는 원리는?", a: "backward 때 모든 GPU의 그레이디언트를 평균(all-reduce)하여 같은 업데이트를 적용하기 때문" },
    ] },
    { type: "summary", items: [
      "텐서: 다차원 배열 + 자료형(float32 기본) + GPU 지원",
      "autograd: 계산 그래프 기록 → backward()로 그레이디언트 자동 계산",
      "nn.Module: __init__ 에 층, forward 에 흐름, 파라미터 자동 관리",
      "Dataset(샘플 하나) + DataLoader(배치·셔플·병렬)",
      "훈련 루프 5줄: forward → loss → zero_grad → backward → step",
      "GPU: 모델과 데이터를 같은 장치로, 다중 GPU는 DDP",
    ], next: "이제 2장으로 돌아가 이 도구들로 LLM용 데이터 파이프라인을 만들어 봅니다." },
    { type: "credits" },
  ],
};
