module.exports = {
  title: "4장 밑바닥부터 GPT 모델 구현하기", short: "4장 GPT 모델 구현",
  slides: [
    { type: "cover", kicker: "CHAPTER 4 · 실습 워크북", title: "밑바닥부터\nGPT 모델 구현하기", subtitle: "층 정규화, GELU 피드포워드, 숏컷 연결, 트랜스포머 블록을 조립해 1억 2,400만 파라미터 GPT-2를 완성하고 텍스트를 생성합니다", meta: "교재: 4장 (4.1~4.7)  |  노트북: Chapter04/01_main-chapter-code/ch04.ipynb  |  소요: 6시간 (3회차)", chips: ["LayerNorm", "GELU", "숏컷 연결", "트랜스포머 블록", "GPTModel"], hi: 4 },
    { type: "cards", title: "학습 목표", tag: { text: "목표", kind: "concept" }, cards: [
      { h: "GPT 전체 구조", t: "임베딩 → 트랜스포머 블록 ×N → 최종 정규화 → 출력층의 흐름을 그리고 설명한다" },
      { h: "구성 요소 구현", t: "`LayerNorm`, `GELU`, `FeedForward`, 숏컷 연결을 직접 구현하고 역할을 설명한다" },
      { h: "모델 조립", t: "`TransformerBlock` 과 `GPTModel` 을 완성하고 파라미터 수·메모리를 계산한다" },
      { h: "텍스트 생성", t: "탐욕적 디코딩 `generate_text_simple` 로 토큰을 하나씩 생성한다" },
    ] },
    { type: "stack", title: "GPT-2 모델 전체 구조", sideTitle: "이 장의 조립 순서", layers: [
      { name: "입력 토큰 ID", shape: "(b, T)" },
      { name: "토큰 임베딩 + 위치 임베딩 (2장)", shape: "(b, T, 768)" },
      { name: "드롭아웃", shape: "(b, T, 768)" },
      { name: "LayerNorm → 마스크드 멀티 헤드 어텐션 (3장) → 드롭아웃 → +숏컷", shape: "(b, T, 768)", dark: true },
      { name: "LayerNorm → 피드포워드 (GELU) → 드롭아웃 → +숏컷", shape: "(b, T, 768)", dark: true },
      { name: "최종 LayerNorm", shape: "(b, T, 768)" },
      { name: "출력층 Linear(768 → 50257)", shape: "(b, T, 50257)", hi: true },
    ], repeat: { range: [3, 4], label: "트랜스포머 블록 × 12" }, points: [
      "4.1 더미 모델로 뼈대 만들기",
      "4.2 층 정규화 `LayerNorm`",
      "4.3 `GELU` + `FeedForward`",
      "4.4 숏컷(잔차) 연결",
      "4.5 `TransformerBlock`",
      "4.6 `GPTModel` 완성, 파라미터 계산",
      "4.7 텍스트 생성",
      "출력 **로짓**은 어휘 50,257개 각각의 점수",
    ] },

    { type: "section", num: "1", title: "구조 구현하기: 설정과 더미 모델", desc: "4.1절 · GPT_CONFIG_124M, DummyGPTModel 로 데이터 흐름 확인" },
    { type: "table", title: "4.1 GPT_CONFIG_124M 설정 딕셔너리", head: ["키", "값", "의미"], colW: [2.8, 1.6, 7.7], rows: [
      ["`vocab_size`", "50257", "BPE 토크나이저 어휘사전 크기 (2장)"],
      ["`context_length`", "1024", "모델이 한 번에 처리하는 최대 토큰 수 = 위치 임베딩 개수"],
      ["`emb_dim`", "768", "임베딩 차원 = 모든 블록의 입출력 차원"],
      ["`n_heads`", "12", "멀티 헤드 어텐션의 헤드 수 (head_dim = 64)"],
      ["`n_layers`", "12", "트랜스포머 블록 개수"],
      ["`drop_rate`", "0.1", "드롭아웃 비율 (10%)"],
      ["`qkv_bias`", "False", "Q·K·V 선형층 편향 사용 여부 (5장 가중치 로드 시 True)"],
    ], note: "설정을 딕셔너리 하나로 관리하면 GPT-2 medium/large/xl 로 바꿀 때 값만 교체하면 됩니다." },
    { type: "code", title: "4.1 DummyGPTModel: 뼈대 먼저 만들기", file: "ch04.ipynb", code:
`import torch
import torch.nn as nn

GPT_CONFIG_124M = {
    "vocab_size": 50257,    # 어휘사전 크기
    "context_length": 1024, # 문맥 길이
    "emb_dim": 768,         # 임베딩 차원
    "n_heads": 12,          # 어텐션 헤드 개수
    "n_layers": 12,         # 층 개수
    "drop_rate": 0.1,       # 드롭아웃 비율
    "qkv_bias": False       # 쿼리, 키, 값을 만들 때 편향 포함 여부
}

class DummyGPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        # Use a placeholder for TransformerBlock
        self.trf_blocks = nn.Sequential(
            *[DummyTransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        # Use a placeholder for LayerNorm
        self.final_norm = DummyLayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits

class DummyTransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
    def forward(self, x):
        return x   # 아무것도 하지 않고 입력을 그대로 반환

class DummyLayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()
    def forward(self, x):
        return x`, points: [
      "**톱다운 개발**: 인터페이스(입출력 크기)를 먼저 확정하고 내부는 나중에 채움",
      "`nn.Sequential(*[...])`: 블록 12개를 순서대로 연결",
      "`device=in_idx.device`: 입력과 같은 장치(CPU/GPU)에 위치 ID 생성",
      "`bias=False` 출력층: GPT-2 원본과 동일",
      "더미 블록이라도 출력 크기 `(b, T, 50257)` 는 최종 모델과 같음",
    ] },
    { type: "codeout", title: "4.1 더미 모델로 데이터 흐름 확인", file: "ch04.ipynb", code:
`import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")
batch = []
txt1 = "Every effort moves you"
txt2 = "Every day holds a"

batch.append(torch.tensor(tokenizer.encode(txt1)))
batch.append(torch.tensor(tokenizer.encode(txt2)))
batch = torch.stack(batch, dim=0)
print(batch)

torch.manual_seed(123)
model = DummyGPTModel(GPT_CONFIG_124M)
logits = model(batch)
print("출력 크기:", logits.shape)`, out:
`tensor([[6109, 3626, 6100,  345],
        [6109, 1110, 6622,  257]])

출력 크기: torch.Size([2, 4, 50257])`, check: "출력은 **토큰 위치마다 50,257개의 점수(로짓)** 입니다. 위치 i의 로짓은 'i번째 토큰 다음에 올 토큰'의 점수입니다. 4.7절에서 마지막 위치의 로짓만 사용해 다음 토큰을 고릅니다." },

    { type: "section", num: "2", title: "층 정규화", desc: "4.2절 · 활성화 값을 평균 0, 분산 1로 맞춰 학습 안정화" },
    { type: "bullets", title: "왜 층 정규화가 필요한가", lead: "깊은 신경망에서는 층을 지날 때마다 값의 크기가 들쭉날쭉해져 **그레이디언트 폭주·소실**이 생기고 학습이 불안정해집니다.", bullets: [
      "**층 정규화(Layer Normalization)**: 각 샘플·각 토큰 벡터 안에서 **특성 차원(마지막 축)** 의 평균을 0, 분산을 1로 맞춤",
      "배치 정규화와 달리 **배치 크기와 무관** → 추론 시 배치 1이어도 동일하게 동작",
      "학습 가능한 `scale`(γ), `shift`(β) 로 필요하면 원래 분포로 되돌릴 수 있음",
      "`eps=1e-5`: 분산이 0일 때 0으로 나누는 것을 방지",
      "GPT-2는 어텐션·피드포워드 **앞에** 정규화 (Pre-LayerNorm) → 깊은 모델에서 더 안정적",
    ], side: { title: "수식", dark: true, text: ["`μ = mean(x)`", "`σ² = var(x, unbiased=False)`", "`x̂ = (x − μ) / √(σ² + ε)`", "`y = γ · x̂ + β`", "통계는 `dim=-1` (임베딩 차원)으로 계산"] } },
    { type: "codeout", title: "4.2 정규화를 손으로 해 보기", file: "ch04.ipynb", code:
`torch.manual_seed(123)
batch_example = torch.randn(2, 5)  # 샘플 2개, 특성 5개
layer = nn.Sequential(nn.Linear(5, 6), nn.ReLU())
out = layer(batch_example)
print(out)

mean = out.mean(dim=-1, keepdim=True)
var = out.var(dim=-1, keepdim=True)
print("평균:\\n", mean)
print("분산:\\n", var)

out_norm = (out - mean) / torch.sqrt(var)
torch.set_printoptions(sci_mode=False)
print("평균:\\n", out_norm.mean(dim=-1, keepdim=True))
print("분산:\\n", out_norm.var(dim=-1, keepdim=True))`, out:
`tensor([[0.2260, 0.3470, 0.0000, 0.2216, 0.0000, 0.0000],
        [0.2133, 0.2394, 0.0000, 0.5198, 0.3297, 0.0000]])
평균:
 tensor([[0.1324],
        [0.2170]])
분산:
 tensor([[0.0231],
        [0.0398]])

정규화 후 평균:
 tensor([[0.0000],
        [0.0000]])
정규화 후 분산:
 tensor([[1.0000],
        [1.0000]])`, split: 6.6, check: "`keepdim=True` 를 써야 결과 크기가 `(2, 1)` 로 유지되어 `(2, 6)` 텐서와 브로드캐스팅 연산이 됩니다. 빼면 `(2,)` 가 되어 오류나 엉뚱한 결과가 납니다." },
    { type: "code", title: "4.2 LayerNorm 클래스", file: "ch04.ipynb", code:
`class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift

ln = LayerNorm(emb_dim=5)
out_ln = ln(batch_example)
mean = out_ln.mean(dim=-1, keepdim=True)
var = out_ln.var(dim=-1, unbiased=False, keepdim=True)
print("평균:\\n", mean)     # 0
print("분산:\\n", var)      # 1`, points: [
      "`scale` 초기값 1, `shift` 초기값 0 → 처음엔 순수 정규화",
      "`unbiased=False`: n으로 나누는 분산 (n-1이 아님) → GPT-2 원본 구현과 호환",
      "임베딩 차원이 768처럼 크면 n과 n-1 차이는 무시할 만함",
      "PyTorch 내장 `nn.LayerNorm(emb_dim)` 과 결과가 같음 → 실습 4-1",
    ] },
    { type: "lab", id: "4-1", title: "직접 만든 LayerNorm vs nn.LayerNorm", goal: "직접 구현한 층 정규화가 PyTorch 내장 구현과 수치적으로 같음을 검증하고 차이를 분석한다",
      steps: ["`x = torch.randn(4, 10, 768)` 생성", "직접 만든 `LayerNorm(768)` 과 `nn.LayerNorm(768, eps=1e-5)` 각각에 통과", "`torch.allclose(y1, y2, atol=1e-5)` 확인", "`unbiased=True` 로 바꾼 버전도 비교 → 차이의 최댓값 출력", "`emb_dim` 을 5, 64, 768로 바꿔 unbiased 차이가 어떻게 줄어드는지 표로 정리", "두 모듈의 파라미터 이름과 크기 출력 (`named_parameters`)"],
      check: ["기본 설정에서 allclose = True", "unbiased 차이가 차원이 클수록 작아짐", "nn.LayerNorm 파라미터명이 `weight`, `bias` 임을 확인"],
      submit: "`lab4-1.ipynb` + 표",
      answer: "n/(n-1) 비율 차이: 정규화 값은 √((n-1)/n) 배만큼 다름 → n=5: 약 10.6%, n=768: 약 0.07%. nn.LayerNorm은 weight(=scale), bias(=shift) 이름을 사용. 5장 가중치 로드 시 이름 매핑이 중요." },

    { type: "section", num: "3", title: "GELU와 피드포워드 네트워크", desc: "4.3절 · 부드러운 활성화 함수와 4배 확장 MLP" },
    { type: "codeout", title: "4.3 GELU 활성화 함수", desc: "ReLU 대신 GPT-2가 사용하는 GELU를 tanh 근사식으로 구현합니다.", file: "ch04.ipynb", code:
`class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (x + 0.044715 * torch.pow(x, 3))
        ))

import matplotlib.pyplot as plt
gelu, relu = GELU(), nn.ReLU()
x = torch.linspace(-3, 3, 100)
y_gelu, y_relu = gelu(x), relu(x)

plt.figure(figsize=(8, 3))
for i, (y, label) in enumerate(zip([y_gelu, y_relu], ["GELU", "ReLU"]), 1):
    plt.subplot(1, 2, i)
    plt.plot(x, y)
    plt.title(f"{label} activation function")
    plt.grid(True)
plt.tight_layout(); plt.show()`, out:
`[그래프 2개]

GELU: 0 근처에서 부드러운 곡선,
      음수 영역에서 작은 음수 값
      (최솟값 약 -0.17)

ReLU: x<0 이면 0, x>0 이면 x
      0에서 꺾임`, split: 7.6, check: "GELU는 **모든 지점에서 미분 가능**하고 음수 입력에도 작은 그레이디언트가 흐릅니다. ReLU의 '죽은 뉴런' 문제를 줄여 깊은 모델 학습에 유리합니다." },
    { type: "code", title: "4.3 FeedForward 모듈", file: "ch04.ipynb", code:
`class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)

ffn = FeedForward(GPT_CONFIG_124M)
x = torch.rand(2, 3, 768)   # [batch_size, num_token, emb_size]
out = ffn(x)
print(out.shape)            # torch.Size([2, 3, 768])`, points: [
      "768 → **3072** (4배 확장) → GELU → 768 (원래 차원 복원)",
      "확장된 고차원 공간에서 더 풍부한 표현을 학습",
      "어텐션: 토큰 **사이**의 정보 교환 / 피드포워드: 각 토큰 **내부**의 변환",
      "각 토큰 위치에 **같은 가중치**를 독립적으로 적용 (position-wise)",
      "파라미터 수: 768×3072+3072 + 3072×768+768 = **4,722,432**",
    ] },
    { type: "lab", id: "4-2", title: "GELU vs ReLU 그레이디언트 비교", goal: "두 활성화 함수의 도함수를 autograd로 그려 학습 관점의 차이를 이해한다",
      steps: ["`x = torch.linspace(-3, 3, 200, requires_grad=True)`", "`GELU()(x).sum().backward()` 로 `x.grad` 를 얻어 GELU 도함수 계산 (x.grad 초기화 주의)", "같은 방법으로 ReLU 도함수 계산", "함수값과 도함수를 2×2 subplot으로 그리기", "`torch.nn.functional.gelu(x, approximate='tanh')` 와 직접 구현의 최대 오차 출력", "x = -1, 0, 1 에서 두 도함수 값을 표로 비교하고 의미 해석"],
      check: ["ReLU 도함수는 0 또는 1의 계단 모양", "GELU 도함수는 연속이며 음수 구간에서 0이 아닌 값", "내장 함수와 오차 < 1e-6"],
      submit: "그래프 이미지 + 표",
      answer: "x.grad = None 또는 새 텐서로 다시 만들어야 누적되지 않음. GELU'(−1)≈−0.083, GELU'(0)=0.5, GELU'(1)≈1.083. ReLU'은 0/1. 음수 입력에도 그레이디언트가 흘러 학습이 지속됨." },

    { type: "section", num: "4", title: "숏컷 연결", desc: "4.4절 · 잔차 연결로 그레이디언트 소실 막기" },
    { type: "code", title: "4.4 숏컷 연결 실험용 심층 신경망", file: "ch04.ipynb", code:
`class ExampleDeepNeuralNetwork(nn.Module):
    def __init__(self, layer_sizes, use_shortcut):
        super().__init__()
        self.use_shortcut = use_shortcut
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Linear(layer_sizes[0], layer_sizes[1]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[1], layer_sizes[2]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[2], layer_sizes[3]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[3], layer_sizes[4]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[4], layer_sizes[5]), GELU())
        ])

    def forward(self, x):
        for layer in self.layers:
            layer_output = layer(x)
            if self.use_shortcut and x.shape == layer_output.shape:
                x = x + layer_output       # 숏컷: 입력을 출력에 더함
            else:
                x = layer_output
        return x

def print_gradients(model, x):
    output = model(x)
    target = torch.tensor([[0.]])
    loss = nn.MSELoss()(output, target)
    loss.backward()
    for name, param in model.named_parameters():
        if 'weight' in name:
            print(f"{name}의 평균 그레이디언트는 {param.grad.abs().mean().item()}입니다.")`, points: [
      "숏컷(잔차, residual) 연결: `x = x + f(x)`",
      "역전파 시 덧셈 경로로 그레이디언트가 **그대로 전달**됨",
      "크기가 같을 때만 더할 수 있음 → `x.shape == layer_output.shape` 검사",
      "ResNet(이미지)에서 시작되어 트랜스포머의 필수 요소가 됨",
    ] },
    { type: "codeout", title: "4.4 숏컷 유무에 따른 그레이디언트", file: "ch04.ipynb", code:
`layer_sizes = [3, 3, 3, 3, 3, 1]
sample_input = torch.tensor([[1., 0., -1.]])

torch.manual_seed(123)
model_without_shortcut = ExampleDeepNeuralNetwork(
    layer_sizes, use_shortcut=False)
print_gradients(model_without_shortcut, sample_input)

torch.manual_seed(123)
model_with_shortcut = ExampleDeepNeuralNetwork(
    layer_sizes, use_shortcut=True)
print_gradients(model_with_shortcut, sample_input)`, out:
`[숏컷 없음]
layers.0.0.weight  0.000202
layers.1.0.weight  0.000120
layers.2.0.weight  0.000715
layers.3.0.weight  0.001399
layers.4.0.weight  0.005050

[숏컷 있음]
layers.0.0.weight  0.221698
layers.1.0.weight  0.206941
layers.2.0.weight  0.328970
layers.3.0.weight  0.266573
layers.4.0.weight  1.325854`, check: "숏컷이 없으면 입력 쪽(layers.0)으로 갈수록 그레이디언트가 **수십 배 작아집니다**(소실). 숏컷이 있으면 앞쪽 층도 비슷한 크기의 그레이디언트를 받습니다." },
    { type: "lab", id: "4-3", title: "깊이를 늘리면 소실은 얼마나 심해질까", goal: "층 수를 늘려 가며 숏컷 연결의 효과를 정량적으로 측정한다",
      steps: ["`ExampleDeepNeuralNetwork` 를 `nn.ModuleList([... for i in range(n_layers)])` 형태로 일반화 (마지막 층만 출력 1)", "n_layers = 5, 10, 20, 40 에 대해 숏컷 유/무 모델 생성 (시드 123)", "**첫 번째 층** 가중치의 평균 그레이디언트 크기 기록", "결과를 로그 스케일 y축 그래프로 그리기 (`plt.yscale('log')`)", "GELU를 `nn.Sigmoid()` 로 바꿔 같은 실험 반복 → 차이 해석"],
      check: ["숏컷 없음: 층이 깊을수록 첫 층 그레이디언트가 지수적으로 감소", "숏컷 있음: 깊어져도 큰 감소 없음", "시그모이드에서 소실이 더 심함을 설명"],
      submit: "그래프 + 해석 5줄",
      answer: "시그모이드 도함수 최대 0.25라 층을 지날 때마다 그레이디언트가 크게 줄어듦. 숏컷은 ∂(x+f(x))/∂x = 1 + f'(x) 이므로 최소 1의 경로가 보장됨." },

    { type: "section", num: "5", title: "트랜스포머 블록과 GPT 모델", desc: "4.5 ~ 4.6절 · 모든 부품을 조립하고 파라미터 수 계산" },
    { type: "code", title: "4.5 TransformerBlock 클래스", file: "ch04.ipynb", code:
`# 3장 MultiHeadAttention 을 포함한 파일을 다운로드 (Colab/로컬 공통)
# !wget https://bit.ly/43BW1j3 -O previous_chapters.py
from previous_chapters import MultiHeadAttention

class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"])
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        # 어텐션 블록을 위한 숏컷 연결
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)  # 크기: [batch_size, num_tokens, emb_size]
        x = self.drop_shortcut(x)
        x = x + shortcut  # 원래 입력을 더합니다.

        # 피드 포워드 블록을 위한 숏컷 연결
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut  # 원래 입력을 더합니다.
        return x`, points: [
      "로컬에서는 `wget` 대신 저장소의 `Chapter04/01_main-chapter-code/previous_chapters.py` 를 같은 폴더에 복사",
      "**Pre-LN** 구조: 정규화 → 서브층 → 드롭아웃 → 숏컷 덧셈",
      "서브층 2개 (어텐션, 피드포워드) 각각에 숏컷",
      "입력과 출력 크기가 같아서 블록을 여러 개 쌓을 수 있음",
      "블록 하나의 파라미터: 어텐션 2,360,064 + FF 4,722,432 + LN 3,072 = **7,085,568**",
    ] },
    { type: "fill", id: "4-4", title: "TransformerBlock forward 빈칸 채우기", desc: "Pre-LN 순서를 생각하며 forward 를 완성하세요. 완성 후 `(2, 4, 768)` 입력의 출력 크기를 확인합니다.", code:
`def forward(self, x):
    # 1) 어텐션 서브층
    shortcut = ____                 # (A)
    x = self.____(x)                # (B) 첫 번째 정규화
    x = self.att(x)
    x = self.drop_shortcut(x)
    x = ____ + ____                 # (C)

    # 2) 피드포워드 서브층
    shortcut = x
    x = self.norm2(x)
    x = self.____(x)                # (D)
    x = self.drop_shortcut(x)
    x = x + shortcut
    return x

torch.manual_seed(123)
x = torch.rand(2, 4, 768)
block = TransformerBlock(GPT_CONFIG_124M)
print(block(x).shape)     # (E) 예상 크기를 먼저 적고 실행`, hints: ["(A) 블록에 들어온 원래 입력", "(B) `__init__` 에서 정의한 이름", "(C) 서브층 출력 + 숏컷", "(D) 피드포워드 모듈 속성명", "(E) 입력과 같은 크기", "추가 질문: norm을 att **뒤**에 두는 Post-LN과 무엇이 다를까?"],
      answer: "(A) x  (B) norm1  (C) x + shortcut  (D) ff  (E) torch.Size([2, 4, 768])\nPost-LN(원조 트랜스포머)은 x = norm(x + sublayer(x)). 깊은 모델에서 학습률 웜업 없이는 불안정해지기 쉬워 GPT-2 이후 Pre-LN이 표준." },
    { type: "code", title: "4.6 GPTModel 완성", file: "ch04.ipynb  (gpt.py 에도 동일 코드)", code:
`class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(
            cfg["emb_dim"], cfg["vocab_size"], bias=False
        )

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds  # 크기 [batch_size, num_tokens, emb_size]
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits

torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
out = model(batch)
print("출력 크기:", out.shape)     # torch.Size([2, 4, 50257])`, points: [
      "더미 모델에서 **Dummy만 진짜 클래스로 교체**하면 완성",
      "이 클래스가 5·6·7장과 부록 D·E에서 계속 쓰이는 GPT 모델",
      "아직 학습 전이므로 출력은 무작위 로짓",
      "`gpt.py` 를 실행하면 모델 생성과 텍스트 생성이 한 번에 동작",
    ] },
    { type: "codeout", title: "4.6 파라미터 수와 가중치 묶기", file: "ch04.ipynb", code:
`total_params = sum(p.numel() for p in model.parameters())
print(f"총 파라미터 개수: {total_params:,}")

print("토큰 임베딩 층:", model.tok_emb.weight.shape)
print("출력 층:", model.out_head.weight.shape)

total_params_gpt2 = total_params - sum(
    p.numel() for p in model.out_head.parameters())
print(f"가중치 묶기 고려: {total_params_gpt2:,}")

# float32 = 파라미터당 4바이트
total_size_mb = total_params * 4 / (1024 * 1024)
print(f"필요한 메모리: {total_size_mb:.2f} MB")`, out:
`총 파라미터 개수: 163,009,536

토큰 임베딩 층: torch.Size([50257, 768])
출력 층: torch.Size([50257, 768])

가중치 묶기 고려: 124,412,160

필요한 메모리: 621.83 MB`, check: "GPT-2 원본은 **가중치 묶기(weight tying)**: 출력층이 토큰 임베딩 행렬을 공유해 124M이 됩니다. 이 과목에서는 성능상 이유로 분리해 두지만, 5장 가중치 로드 시 같은 값을 두 곳에 넣습니다." },
    { type: "lab", id: "4-5", title: "모델 해부: 구성 요소별 파라미터 지도", goal: "GPTModel의 파라미터가 어디에 얼마나 분포하는지 표와 차트로 정리한다",
      steps: ["`model.named_children()` 으로 최상위 모듈(tok_emb, pos_emb, trf_blocks, final_norm, out_head)별 파라미터 수 계산", "블록 하나(`model.trf_blocks[0]`) 안에서 att, ff, norm1, norm2 별로 다시 계산", "전체 대비 비율(%)을 표로 정리하고 원그래프 그리기", "`torch.save(model.state_dict(), 'gpt124.pth')` 후 `os.path.getsize` 로 실제 파일 크기 확인 → 계산값과 비교", "`model.half()` 로 float16 변환 후 다시 저장해 크기 비교"],
      check: ["합계 = 163,009,536", "임베딩+출력층이 전체의 약 47%임을 확인", "float16 파일이 약 절반 크기"],
      submit: "표 + 원그래프 + 파일 크기 비교",
      answer: "tok_emb 38,597,376 / pos_emb 786,432 / trf_blocks 12×7,085,568=85,026,816 / final_norm 1,536 / out_head 38,597,376. 임베딩+출력층 = 77.98M (47.8%). 파일 크기는 약 622MB(float32), 약 311MB(float16)에 메타데이터와 mask 버퍼가 조금 더해짐." },

    { type: "section", num: "6", title: "텍스트 생성", desc: "4.7절 · 로짓 → 확률 → 다음 토큰, 반복으로 문장 만들기" },
    { type: "steps", title: "다음 토큰 하나를 고르는 과정", steps: [
      { h: "입력 자르기", t: ["최근 `context_size` 토큰만 사용", "`idx[:, -context_size:]`"] },
      { h: "모델 실행", t: ["로짓 `(b, T, 50257)`", "`torch.no_grad()`"] },
      { h: "마지막 위치", t: ["`logits[:, -1, :]`", "→ `(b, 50257)`"] },
      { h: "확률·선택", t: ["`softmax` → `argmax`", "탐욕적 디코딩"] },
      { h: "이어 붙이기", t: ["`torch.cat` 으로 추가", "max_new_tokens번 반복"] },
    ], foot: "소프트맥스는 순서를 바꾸지 않으므로 argmax 결과는 로짓에서 바로 구해도 같습니다. 확률로 바꾸는 것은 5장의 샘플링 전략을 위한 준비입니다." },
    { type: "code", title: "4.7 generate_text_simple 함수", file: "ch04.ipynb", code:
`def generate_text_simple(model, idx, max_new_tokens, context_size):
    # idx는 현재 문맥이 담긴 (batch, n_tokens) 크기의 인덱스 배열입니다
    for _ in range(max_new_tokens):

        # 현재 문맥이 모델이 지원하는 문맥 크기를 초과하면 잘라냅니다.
        idx_cond = idx[:, -context_size:]

        # 예측을 만듭니다.
        with torch.no_grad():
            logits = model(idx_cond)

        # 마지막 타임 스텝만 사용: (batch, n_token, vocab_size) -> (batch, vocab_size)
        logits = logits[:, -1, :]

        # 확률을 얻기 위해 소프트맥스를 적용합니다.
        probas = torch.softmax(logits, dim=-1)  # (batch, vocab_size)

        # 가장 높은 확률 값을 가진 항목의 인덱스를 얻습니다.
        idx_next = torch.argmax(probas, dim=-1, keepdim=True)  # (batch, 1)

        # 선택한 인덱스를 현재 시퀀스에 추가합니다.
        idx = torch.cat((idx, idx_next), dim=1)  # (batch, n_tokens+1)

    return idx`, points: [
      "**자기회귀 생성**: 출력을 다시 입력으로 (1장)",
      "`torch.no_grad()`: 생성 시에는 그레이디언트 불필요 → 메모리·속도 절약",
      "`keepdim=True`: `(batch, 1)` 모양을 유지해야 `cat` 가능",
      "매 반복마다 전체 시퀀스를 다시 계산 → 실전에서는 **KV 캐시**로 최적화",
    ] },
    { type: "codeout", title: "4.7 학습 전 모델로 텍스트 생성", file: "ch04.ipynb", code:
`start_context = "Hello, I am"
encoded = tokenizer.encode(start_context)
print("인코딩된 ID:", encoded)
encoded_tensor = torch.tensor(encoded).unsqueeze(0)
print("encoded_tensor.shape:", encoded_tensor.shape)

model.eval()   # 드롭아웃 끄기
out = generate_text_simple(
    model=model,
    idx=encoded_tensor,
    max_new_tokens=6,
    context_size=GPT_CONFIG_124M["context_length"]
)
print("출력:", out)
print("출력 길이:", len(out[0]))
print(tokenizer.decode(out.squeeze(0).tolist()))`, out:
`인코딩된 ID: [15496, 11, 314, 716]
encoded_tensor.shape: torch.Size([1, 4])

출력: tensor([[15496,    11,   314,   716,
               17238, 17994,  6766,  3592,
                9399,  7893]])
출력 길이: 10

Hello, I am exploitationasonable sky
societyIO asks`, check: "아직 **학습하지 않은 무작위 가중치**라 의미 없는 단어가 나오는 것이 정상입니다. (최신 PyTorch에서는 `Featureiman Byeswickattribute argue` 처럼 다른 단어가 나올 수 있음) 5장에서 훈련하고, 사전 훈련된 GPT-2 가중치를 불러오면 자연스러운 문장이 생성됩니다." },
    { type: "lab", id: "4-6", title: "생성 과정 들여다보기: 후보 토큰 출력", goal: "매 단계에서 모델이 고려한 상위 후보와 확률을 출력하는 디버깅용 생성 함수를 만든다",
      steps: ["`generate_text_simple` 를 복사해 `generate_verbose(model, idx, max_new_tokens, context_size, tokenizer, k=3)` 작성", "매 반복마다 `torch.topk(probas, k)` 로 상위 k개 토큰과 확률을 구함", "`[단계 1] ' exploitation'(0.0001) | ' sky'(0.0001) | ...` 형식으로 출력", "학습 전 모델에서 확률 분포가 거의 평평함을 확인 (최댓값도 1e-4 안팎, 균등 분포는 1/50257≈2e-5)", "`model.train()` 상태(드롭아웃 켜짐)로 두 번 실행해 결과가 달라지는지 확인하고 이유 설명", "5장 이후 학습된 모델에서 다시 실행할 수 있도록 함수를 `my_gen.py` 에 저장"],
      check: ["단계마다 후보 k개 출력", "학습 전 최대 확률이 매우 작음 (1e-4 안팎)", "eval/train 모드 차이 설명"],
      submit: "`my_gen.py` + 실행 결과 캡처",
      answer: "top_p, top_i = torch.topk(probas[0], k); [(tokenizer.decode([i]), round(p.item(),5)) for p,i in zip(top_p, top_i)]. 학습 전 로짓은 작은 무작위 값이라 소프트맥스가 거의 평평함 → 최댓값도 2~3e-4 수준(검증 실행 예: ' Laur' 0.00025). 균등 분포라면 1/50257 ≈ 2e-5. train 모드에서는 드롭아웃 때문에 같은 입력에도 결과가 바뀔 수 있음." },
    { type: "trouble", rows: [
      ["`ModuleNotFoundError: previous_chapters`", "같은 폴더에 파일이 없음", "저장소의 `Chapter04/.../previous_chapters.py` 를 노트북 폴더로 복사"],
      ["`IndexError: index out of range` (pos_emb)", "입력 길이 > context_length", "`idx[:, -context_size:]` 로 자르기"],
      ["`RuntimeError: Tensors must have same number of dimensions` (cat)", "idx_next 가 1차원", "`argmax(..., keepdim=True)`"],
      ["CPU 메모리 부족 / 커널 종료", "GPT 모델 여러 개를 동시에 생성", "`del model; gc.collect()`, 커널 재시작"],
      ["생성 결과가 매번 다름", "`model.eval()` 미호출 (드롭아웃)", "생성 전 `model.eval()`"],
      ["파라미터 수가 124M이 아님", "출력층을 별도로 두었기 때문 (정상)", "가중치 묶기 개념 참고"],
    ] },
    { type: "quiz", qs: [
      { q: "층 정규화는 어떤 차원 방향으로 평균·분산을 계산하나요?", a: "마지막 차원(임베딩/특성 차원, dim=-1). 각 토큰 벡터마다 독립적으로" },
      { q: "피드포워드 네트워크의 은닉층 크기는 emb_dim의 몇 배인가요?", a: "4배 (768 → 3072 → 768)" },
      { q: "숏컷 연결이 그레이디언트 소실을 막는 원리는?", a: "x + f(x)의 미분에 항상 1이 포함되어 역전파 시 그레이디언트가 덧셈 경로로 직접 전달됨" },
      { q: "GPTModel 총 파라미터가 163M인데 GPT-2가 124M이라 불리는 이유는?", a: "원본은 출력층과 토큰 임베딩이 가중치를 공유(weight tying)하기 때문. 163M − 38.6M ≈ 124M" },
      { q: "텍스트 생성 시 마지막 위치의 로짓만 사용하는 이유는?", a: "마지막 위치의 출력이 지금까지의 전체 문맥을 보고 '다음 토큰'을 예측한 값이기 때문" },
      { q: "GPT-2가 사용하는 정규화 배치 방식(Pre-LN)의 특징은?", a: "서브층(어텐션/FF) 앞에 LayerNorm을 둠. 깊은 모델에서 학습이 안정적" },
    ] },
    { type: "summary", items: [
      "GPT = 임베딩 → 트랜스포머 블록 ×12 → 최종 LayerNorm → 출력층",
      "LayerNorm: 토큰 벡터별 평균 0, 분산 1 + 학습 가능한 scale/shift",
      "FeedForward: 768→3072→768, GELU 활성화",
      "숏컷 연결로 깊은 네트워크의 그레이디언트 소실 방지",
      "GPTModel 파라미터 163M (가중치 묶기 시 124M), float32 약 622MB",
      "generate_text_simple: 마지막 로짓 → argmax → 이어 붙이기 반복",
    ], next: "5장에서는 손실 함수와 혼잡도로 생성 품질을 측정하고, 훈련 루프로 모델을 직접 학습시킨 뒤, OpenAI의 GPT-2 가중치를 불러옵니다." },
    { type: "homework", items: [
      { h: "성능 분석 보너스", t: ["`Chapter04/02_performance-analysis` 실행", "FLOPs 계산과 GPU 사용률 해석"] },
      { h: "GPT-2 크기별 모델", t: ["medium·large·xl 설정으로 GPTModel 생성 (메모리 주의, 생성 후 바로 삭제)", "파라미터 수와 float32 크기 표 작성"] },
      { h: "KV 캐시 조사", t: ["generate 반복마다 중복 계산되는 부분을 찾아 설명", "KV 캐시가 어떤 텐서를 저장하는지 그림으로 정리"] },
    ] },
    { type: "credits" },
  ],
};
