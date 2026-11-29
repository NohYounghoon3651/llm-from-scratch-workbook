module.exports = {
  title: "3장 어텐션 메커니즘 구현하기", short: "3장 어텐션 메커니즘",
  slides: [
    { type: "cover", kicker: "CHAPTER 3 · 실습 워크북", title: "어텐션 메커니즘\n구현하기", subtitle: "가중치 없는 셀프 어텐션에서 시작해 코잘 마스크와 멀티 헤드 어텐션까지, GPT의 심장을 한 단계씩 조립합니다", meta: "교재: 3장 (3.1~3.6)  |  노트북: Chapter03/01_main-chapter-code/ch03.ipynb  |  소요: 6시간 (3회차)", chips: ["셀프 어텐션", "Q · K · V", "스케일링", "코잘 마스크", "멀티 헤드"], hi: 1 },
    { type: "cards", title: "학습 목표", tag: { text: "목표", kind: "concept" }, cards: [
      { h: "어텐션 직관", t: "RNN 인코더-디코더의 한계와 어텐션이 그것을 해결하는 방식을 설명한다" },
      { h: "셀프 어텐션 계산", t: "점곱 → 소프트맥스 → 가중합 3단계로 **문맥 벡터**를 손과 코드로 계산한다" },
      { h: "Q·K·V와 스케일링", t: "학습 가능한 가중치 행렬로 쿼리·키·값을 만들고 √d_k 로 나누는 이유를 안다" },
      { h: "코잘 + 멀티 헤드", t: "미래 토큰을 가리는 마스크, 드롭아웃, 여러 헤드를 병렬 계산하는 `MultiHeadAttention` 을 구현한다" },
    ] },
    { type: "steps", title: "이 장에서 만드는 4가지 어텐션", steps: [
      { h: "단순 셀프 어텐션", t: ["학습 가중치 없음", "입력 벡터끼리 점곱", "3.3절"] },
      { h: "셀프 어텐션", t: ["W_q, W_k, W_v 학습", "스케일드 점곱 어텐션", "3.4절"] },
      { h: "코잘 어텐션", t: ["미래 토큰 마스킹", "드롭아웃 추가", "3.5절"] },
      { h: "멀티 헤드 어텐션", t: ["여러 헤드 병렬", "가중치 분할 구현", "3.6절"] },
    ], foot: "최종 산출물 `MultiHeadAttention` 클래스는 4장 트랜스포머 블록에 그대로 들어갑니다. 코드 한 줄 한 줄을 이해하는 것이 이 과목의 핵심 고비입니다." },

    { type: "section", num: "1", title: "왜 어텐션인가", desc: "3.1 ~ 3.2절 · 긴 시퀀스 모델링의 문제와 어텐션의 등장" },
    { type: "bullets", title: "RNN 인코더-디코더의 병목", lead: "번역할 때 단어를 하나씩 바꾸면 안 됩니다. 문법 구조가 다른 언어 사이에는 **문장 전체 문맥**이 필요합니다.", bullets: [
      "RNN 인코더는 입력 문장을 순서대로 읽으며 **은닉 상태(hidden state)** 하나에 정보를 누적",
      "디코더는 인코더의 **마지막 은닉 상태 하나**만 보고 번역문을 생성",
      "문장이 길어질수록 앞부분 정보가 희미해짐 → 긴 문장 번역 품질 하락",
      "2014년 **바다나우(Bahdanau) 어텐션**: 디코더가 매 단계 인코더의 **모든 위치**를 선택적으로 참조",
      "2017년 트랜스포머: RNN을 없애고 **셀프 어텐션만**으로 시퀀스를 처리",
    ], side: { title: "비유", dark: true, text: ["RNN: 책 한 권을 다 읽고 **요약 한 줄**만 들고 시험 보기", "어텐션: 시험 문제마다 **책의 관련 페이지를 펼쳐 보며** 답하기"] } },
    { type: "table", title: "'셀프' 어텐션의 의미", head: ["구분", "기존 어텐션 (번역 모델)", "셀프 어텐션 (트랜스포머)"], colW: [2.4, 4.85, 4.85], rows: [
      ["누가 누구를 보나", "디코더 단어가 **다른 시퀀스**(인코더 입력)를 참조", "한 시퀀스 안의 각 위치가 **같은 시퀀스의 다른 위치**를 참조"],
      ["목적", "출력 단어에 맞는 입력 위치 찾기", "각 토큰의 표현을 문맥을 반영해 다시 계산"],
      ["결과", "디코더 단계별 문맥 벡터", "모든 입력 토큰에 대한 **문맥 벡터(context vector)**"],
      ["예", "영→독 번역", "GPT, BERT 등 모든 트랜스포머 LLM"],
    ], note: "문맥 벡터 = 입력 벡터를 '다른 모든 토큰의 정보'로 풍부하게 만든 벡터. 이 장의 모든 코드는 결국 문맥 벡터를 계산합니다." },

    { type: "section", num: "2", title: "가중치 없는 단순 셀프 어텐션", desc: "3.3절 · 점곱, 소프트맥스, 가중합 3단계를 손으로 따라가기" },
    { type: "codeout", title: "3.3.1 예제 입력: 6개 토큰, 3차원 임베딩", desc: "\"Your journey starts with one step\" 의 각 단어를 3차원 벡터로 표현했다고 가정합니다.", file: "ch03.ipynb", code:
`import torch

inputs = torch.tensor(
  [[0.43, 0.15, 0.89], # Your     (x^1)
   [0.55, 0.87, 0.66], # journey  (x^2)
   [0.57, 0.85, 0.64], # starts   (x^3)
   [0.22, 0.58, 0.33], # with     (x^4)
   [0.77, 0.25, 0.10], # one      (x^5)
   [0.05, 0.80, 0.55]] # step     (x^6)
)
print(inputs.shape)

# 1단계: 두 번째 토큰(journey)을 쿼리로 점곱
query = inputs[1]
attn_scores_2 = torch.empty(inputs.shape[0])
for i, x_i in enumerate(inputs):
    attn_scores_2[i] = torch.dot(x_i, query)
print(attn_scores_2)`, out:
`torch.Size([6, 3])

tensor([0.9544, 1.4950, 1.4754,
        0.8434, 0.7070, 1.0865])

# 점곱 직접 검산 (x^1 · x^2)
# 0.43*0.55 + 0.15*0.87 + 0.89*0.66
# = 0.9544`, check: "점곱은 **두 벡터가 얼마나 비슷한 방향인지**를 나타냅니다. journey와 가장 비슷한 것은 자기 자신(1.4950)과 starts(1.4754)입니다." },
    { type: "codeout", title: "3.3.1 소프트맥스 정규화와 문맥 벡터", file: "ch03.ipynb", code:
`# 단순 정규화 (합으로 나누기)
attn_weights_2_tmp = attn_scores_2 / attn_scores_2.sum()
print("단순 정규화:", attn_weights_2_tmp)

# 소프트맥스 직접 구현
def softmax_naive(x):
    return torch.exp(x) / torch.exp(x).sum(dim=0)

# 2단계: 파이토치 소프트맥스 (수치적으로 안정적)
attn_weights_2 = torch.softmax(attn_scores_2, dim=0)
print("어텐션 가중치:", attn_weights_2)
print("합:", attn_weights_2.sum())

# 3단계: 입력 벡터의 가중합 = 문맥 벡터
context_vec_2 = torch.zeros(query.shape)
for i, x_i in enumerate(inputs):
    context_vec_2 += attn_weights_2[i] * x_i
print(context_vec_2)`, out:
`단순 정규화:
[0.1455, 0.2278, 0.2249,
 0.1285, 0.1077, 0.1656]

어텐션 가중치:
tensor([0.1385, 0.2379, 0.2333,
        0.1240, 0.1082, 0.1581])
합: tensor(1.)

tensor([0.4419, 0.6515, 0.5683])`, check: "소프트맥스는 항상 **양수이고 합이 1**입니다. `softmax_naive` 는 큰 값에서 오버플로가 날 수 있어 실제로는 `torch.softmax` 를 씁니다." },
    { type: "steps", title: "셀프 어텐션 3단계 요약", steps: [
      { h: "어텐션 점수 ω", t: ["쿼리와 모든 입력의 점곱", "`ω = x_q · x_i`", "크기: (6,)"] },
      { h: "어텐션 가중치 α", t: ["점수에 소프트맥스", "`α = softmax(ω)`", "합 = 1"] },
      { h: "문맥 벡터 z", t: ["입력 벡터의 가중합", "`z = Σ α_i · x_i`", "크기: (3,)"] },
    ], foot: "모든 토큰에 대해 한꺼번에: `attn_scores = inputs @ inputs.T` → `softmax(dim=-1)` → `attn_weights @ inputs` (행렬 곱 3줄)" },
    { type: "codeout", title: "3.3.2 모든 토큰에 대해 행렬 곱으로 계산", file: "ch03.ipynb", code:
`# for 루프 대신 행렬 곱 한 번
attn_scores = inputs @ inputs.T
print(attn_scores)

attn_weights = torch.softmax(attn_scores, dim=-1)
print("모든 행의 합:", attn_weights.sum(dim=-1))

all_context_vecs = attn_weights @ inputs
print(all_context_vecs)`, out:
`tensor([[0.9995, 0.9544, 0.9422, 0.4753, 0.4576, 0.6310],
        [0.9544, 1.4950, 1.4754, 0.8434, 0.7070, 1.0865],
        [0.9422, 1.4754, 1.4570, 0.8296, 0.7154, 1.0605],
        [0.4753, 0.8434, 0.8296, 0.4937, 0.3474, 0.6565],
        [0.4576, 0.7070, 0.7154, 0.3474, 0.6654, 0.2935],
        [0.6310, 1.0865, 1.0605, 0.6565, 0.2935, 0.9450]])

모든 행의 합: tensor([1., 1., 1., 1., 1., 1.])

tensor([[0.4421, 0.5931, 0.5790],
        [0.4419, 0.6515, 0.5683],  ← context_vec_2 와 동일
        [0.4431, 0.6496, 0.5671],
        [0.4304, 0.6298, 0.5510],
        [0.4671, 0.5910, 0.5266],
        [0.4177, 0.6503, 0.5645]])`, split: 5.4, check: "`dim=-1` 은 **마지막 차원(열 방향)** 으로 정규화하라는 뜻입니다. 각 행이 '한 쿼리가 모든 키를 보는 가중치'이므로 행의 합이 1이 됩니다." },
    { type: "lab", id: "3-1", title: "손으로 계산하는 어텐션", goal: "세 번째 토큰 starts를 쿼리로 하는 문맥 벡터를 계산기·손·코드 순서로 검증한다",
      steps: ["`x^3 = [0.57, 0.85, 0.64]` 와 6개 입력의 점곱 6개를 **손(또는 계산기)으로** 계산", "각 점곱에 `exp` 를 적용하고 합으로 나눠 가중치 6개 계산 (소수점 4자리)", "가중치로 입력 벡터의 가중합을 구해 문맥 벡터 `z^3` 계산", "코드로 `torch.softmax(inputs @ inputs[2], dim=0) @ inputs` 를 실행해 비교", "가장 큰 가중치를 받은 토큰 2개와 그 이유를 설명"],
      check: ["점곱 6개가 앞 슬라이드 행렬의 3번째 행과 일치", "가중치 합 = 1.0000", "z^3 ≈ [0.4431, 0.6496, 0.5671]"],
      submit: "손 계산 사진 또는 표 + 검증 코드",
      answer: "점곱: [0.9422, 1.4754, 1.4570, 0.8296, 0.7154, 1.0605]\n가중치: [0.1390, 0.2369, 0.2326, 0.1242, 0.1108, 0.1565]\nz^3 = [0.4431, 0.6496, 0.5671]\njourney와 starts 자기 자신이 가장 큰 가중치 – 벡터 방향이 비슷하기 때문." },

    { type: "section", num: "3", title: "학습 가능한 가중치를 가진 셀프 어텐션", desc: "3.4절 · 쿼리·키·값 행렬과 스케일드 점곱 어텐션" },
    { type: "cards", title: "쿼리 · 키 · 값: 검색 시스템 비유", cols: 3, cards: [
      { h: "쿼리 (Query)", t: ["'내가 지금 찾는 것'", "현재 처리 중인 토큰의 질문", "`q = x @ W_query`"] },
      { h: "키 (Key)", t: ["'나는 이런 정보야' 라는 색인", "쿼리와 점곱해 관련도 계산", "`k = x @ W_key`"] },
      { h: "값 (Value)", t: ["실제로 가져올 내용", "가중치를 곱해 더함", "`v = x @ W_value`"] },
    ], lead: "같은 입력 x를 세 개의 서로 다른 학습 가능 행렬로 투영합니다. 데이터베이스 검색처럼 쿼리로 키를 찾아 값을 꺼낸다고 생각하세요." },
    { type: "codeout", title: "3.4.1 W_q, W_k, W_v 로 투영하기", file: "ch03.ipynb", code:
`x_2 = inputs[1]          # 두 번째 입력 원소
d_in = inputs.shape[1]   # 입력 임베딩 크기, d=3
d_out = 2                # 출력 임베딩 크기, d=2

torch.manual_seed(123)
W_query = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_key   = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_value = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)

query_2 = x_2 @ W_query
keys = inputs @ W_key
values = inputs @ W_value
print(query_2)
print("keys.shape:", keys.shape)

attn_scores_2 = query_2 @ keys.T
print(attn_scores_2)`, out:
`tensor([0.4306, 1.4551])

keys.shape: torch.Size([6, 2])

tensor([1.2705, 1.8524, 1.8111,
        1.0795, 0.5577, 1.5440])`, check: "GPT에서는 보통 `d_in = d_out` 이지만, 여기서는 계산을 따라가기 쉽도록 3→2 차원으로 줄였습니다. `requires_grad=False` 는 출력을 깔끔하게 보기 위한 설정입니다." },
    { type: "codeout", title: "3.4.1 스케일링과 문맥 벡터", file: "ch03.ipynb", code:
`d_k = keys.shape[1]
attn_weights_2 = torch.softmax(
    attn_scores_2 / d_k**0.5, dim=-1)
print(attn_weights_2)

context_vec_2 = attn_weights_2 @ values
print(context_vec_2)`, out:
`tensor([0.1500, 0.2264, 0.2199,
        0.1311, 0.0906, 0.1820])

tensor([0.3061, 0.8210])`, check: "`√d_k` 로 나누는 이유: 차원이 커질수록 점곱 값이 커져 소프트맥스가 한 곳에 몰리고(원-핫에 가까워짐) **그레이디언트가 거의 0**이 됩니다. 그래서 '스케일드' 점곱 어텐션입니다." },
    { type: "code", title: "3.4.2 SelfAttention_v1 → v2", file: "ch03.ipynb", code:
`import torch.nn as nn

class SelfAttention_v1(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.W_query = nn.Parameter(torch.rand(d_in, d_out))
        self.W_key   = nn.Parameter(torch.rand(d_in, d_out))
        self.W_value = nn.Parameter(torch.rand(d_in, d_out))

    def forward(self, x):
        keys = x @ self.W_key
        queries = x @ self.W_query
        values = x @ self.W_value
        attn_scores = queries @ keys.T # omega
        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        return attn_weights @ values

class SelfAttention_v2(nn.Module):
    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key   = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x):
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)
        attn_scores = queries @ keys.T
        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        return attn_weights @ values

torch.manual_seed(123)
sa_v1 = SelfAttention_v1(d_in, d_out)
print(sa_v1(inputs))     # 두 번째 행: [0.3061, 0.8210]
torch.manual_seed(789)
sa_v2 = SelfAttention_v2(d_in, d_out)
print(sa_v2(inputs))     # 3.5절에서 sa_v2 를 재사용합니다`, points: [
      "v1: `nn.Parameter(torch.rand(...))` 로 가중치를 직접 생성",
      "v2: `nn.Linear(bias=False)` 사용 → 더 좋은 **가중치 초기화**로 학습이 안정적",
      "`nn.Linear` 는 내부적으로 `x @ W.T` 를 계산 → 가중치가 (d_out, d_in) 로 **전치되어 저장**",
      "두 클래스의 출력이 다른 것은 초기화 방식이 다르기 때문 (구조는 동일)",
      "`qkv_bias` 옵션: GPT-2 원본 가중치를 불러올 때 True 필요 (5장)",
    ] },
    { type: "lab", id: "3-2", title: "스케일링 실험: √d_k 가 없으면?", goal: "차원이 커질 때 스케일링이 소프트맥스 분포에 미치는 영향을 수치로 확인한다",
      steps: ["`d_k` 를 [2, 16, 64, 256, 1024] 로 바꿔 가며 `q`, `k` 를 표준정규분포 `torch.randn(6, d_k)` 로 생성", "스케일링 없이 `softmax(q @ k.T)` 와 스케일링 후 `softmax(q @ k.T / d_k**0.5)` 를 계산", "각 경우 **행별 최대 가중치의 평균**을 구해 표로 정리", "점곱 값의 표준편차가 대략 `√d_k` 로 커지는지 확인", "결과를 matplotlib 꺾은선 그래프로 그리기 (x: d_k, y: 최대 가중치 평균)"],
      check: ["스케일링 없을 때 d_k가 커질수록 최대 가중치 → 1에 가까워짐", "스케일링 후에는 d_k와 무관하게 비슷한 수준", "그래프에 범례와 축 이름 포함"],
      submit: "표 + 그래프 이미지",
      answer: "독립 표준정규 성분의 점곱 분산은 d_k이므로 표준편차 √d_k. 스케일링 없이 d_k=1024면 점수 차이가 수십 단위라 소프트맥스가 거의 원-핫(최대 가중치 ≈ 0.9~1.0). 스케일링하면 분산이 1로 유지되어 최대 가중치가 0.3~0.5 수준으로 일정." },

    { type: "section", num: "4", title: "코잘 어텐션", desc: "3.5절 · 미래 토큰 가리기, 드롭아웃, CausalAttention 클래스" },
    { type: "bullets", title: "왜 미래를 가려야 할까", lead: "GPT는 **다음 토큰을 예측**하도록 훈련됩니다. 예측할 때 정답(미래 토큰)을 볼 수 있으면 '커닝'이 됩니다.", bullets: [
      "코잘(causal) 어텐션 = 마스크드(masked) 어텐션",
      "위치 i의 토큰은 **위치 0 ~ i 의 토큰만** 참조할 수 있음",
      "어텐션 가중치 행렬에서 **대각선 위쪽(미래)을 0**으로 만들어야 함",
      "방법 1: 소프트맥스 후 하삼각 마스크를 곱하고 다시 정규화",
      "방법 2 (효율적): 소프트맥스 **전에** 미래 위치 점수를 `-inf` 로 채움 → exp(-inf)=0",
      "2장의 입력-타깃 쌍 구조와 결합되어, 시퀀스 하나로 여러 위치의 예측을 동시에 학습",
    ], side: { title: "마스크 모양 (6×6)", dark: true, text: ["`1 0 0 0 0 0`", "`1 1 0 0 0 0`", "`1 1 1 0 0 0`", "`1 1 1 1 0 0`", "`1 1 1 1 1 0`", "`1 1 1 1 1 1`", "`torch.tril(torch.ones(6, 6))`"] } },
    { type: "codeout", title: "3.5.1 방법 1: 소프트맥스 후 마스킹 + 재정규화", file: "ch03.ipynb", code:
`queries = sa_v2.W_query(inputs)
keys = sa_v2.W_key(inputs)
attn_scores = queries @ keys.T
attn_weights = torch.softmax(
    attn_scores / keys.shape[-1]**0.5, dim=-1)

context_length = attn_scores.shape[0]
mask_simple = torch.tril(
    torch.ones(context_length, context_length))
masked_simple = attn_weights * mask_simple

row_sums = masked_simple.sum(dim=-1, keepdim=True)
masked_simple_norm = masked_simple / row_sums
print(masked_simple_norm)`, out:
`tensor([[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.5517, 0.4483, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.3800, 0.3097, 0.3103, 0.0000, 0.0000, 0.0000],
        [0.2758, 0.2460, 0.2462, 0.2319, 0.0000, 0.0000],
        [0.2175, 0.1983, 0.1984, 0.1888, 0.1971, 0.0000],
        [0.1935, 0.1663, 0.1666, 0.1542, 0.1666, 0.1529]])`, split: 5.6, check: "재정규화 후 각 행의 합은 다시 1입니다. 그런데 소프트맥스를 이미 계산한 뒤라 **미래 정보가 분모에 섞였던 것은 아닐까?** → 재정규화하면 수학적으로 영향이 사라집니다. 그래도 방법 2가 더 효율적입니다." },
    { type: "codeout", title: "3.5.1 방법 2: -inf 마스킹 (실제 구현 방식)", file: "ch03.ipynb", code:
`mask = torch.triu(
    torch.ones(context_length, context_length),
    diagonal=1)
masked = attn_scores.masked_fill(
    mask.bool(), -torch.inf)
print(masked)

attn_weights = torch.softmax(
    masked / keys.shape[-1]**0.5, dim=-1)
print(attn_weights)`, out:
`tensor([[0.2899,   -inf,   -inf,   -inf,   -inf,   -inf],
        [0.4656, 0.1723,   -inf,   -inf,   -inf,   -inf],
        [0.4594, 0.1703, 0.1731,   -inf,   -inf,   -inf],
        [0.2642, 0.1024, 0.1036, 0.0186,   -inf,   -inf],
        [0.2183, 0.0874, 0.0882, 0.0177, 0.0786,   -inf],
        [0.3408, 0.1270, 0.1290, 0.0198, 0.1290, 0.0078]])

tensor([[1.0000, 0.0000, ...],
        [0.5517, 0.4483, 0.0000, ...],
        ...  ← 방법 1과 완전히 같은 결과
        [0.1935, 0.1663, 0.1666, 0.1542, 0.1666, 0.1529]])`, split: 5.0, check: "`triu(..., diagonal=1)` 은 **대각선 바로 위부터** 1인 상삼각 행렬, 즉 가려야 할 미래 위치입니다. `tril` 과 헷갈리지 마세요." },
    { type: "codeout", title: "3.5.2 드롭아웃으로 추가 마스킹", desc: "훈련 중에만 어텐션 가중치 일부를 무작위로 0으로 만들어 과대적합을 줄입니다.", file: "ch03.ipynb", code:
`torch.manual_seed(123)
dropout = torch.nn.Dropout(0.5)  # 50% 드롭아웃 비율
example = torch.ones(6, 6)
print(dropout(example))

torch.manual_seed(123)
print(dropout(attn_weights))`, out:
`tensor([[2., 2., 2., 2., 2., 2.],
        [0., 2., 0., 0., 0., 0.],
        [0., 0., 2., 0., 2., 0.],
        [2., 2., 0., 0., 0., 2.],
        [2., 0., 0., 0., 0., 2.],
        [0., 2., 0., 0., 0., 0.]])

※ 0이 되는 위치는 PyTorch 버전·장치에 따라
   달라질 수 있습니다`, check: "살아남은 값은 **1/(1-p) = 2배**로 커집니다. 평균 크기를 유지하기 위한 보정입니다. `model.eval()` 상태에서는 드롭아웃이 꺼집니다. GPT 실전 설정은 0.1 정도입니다." },
    { type: "code", title: "3.5.3 CausalAttention 클래스", file: "ch03.ipynb", code:
`class CausalAttention(nn.Module):

    def __init__(self, d_in, d_out, context_length,
                 dropout, qkv_bias=False):
        super().__init__()
        self.d_out = d_out
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key   = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout) # 추가
        self.register_buffer('mask', torch.triu(torch.ones(context_length, context_length), diagonal=1)) # 추가

    def forward(self, x):
        b, num_tokens, d_in = x.shape # b: 배치 차원
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.transpose(1, 2) # 전치
        attn_scores.masked_fill_(  # _ 메서드는 인플레이스 연산입니다.
            self.mask.bool()[:num_tokens, :num_tokens], -torch.inf)
        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1]**0.5, dim=-1
        )
        attn_weights = self.dropout(attn_weights) # 추가

        context_vec = attn_weights @ values
        return context_vec`, points: [
      "입력이 **배치 차원**을 가짐: `(b, num_tokens, d_in)`",
      "`keys.T` 대신 `keys.transpose(1, 2)` → 배치 차원은 두고 마지막 두 축만 전치",
      "`register_buffer`: 학습 파라미터는 아니지만 `model.to(device)` 시 함께 GPU로 이동",
      "`[:num_tokens, :num_tokens]`: 입력이 context_length보다 짧아도 동작",
      "`masked_fill_` 의 밑줄 = 인플레이스(제자리) 연산",
    ] },
    { type: "codeout", title: "3.5.3 CausalAttention 실행", file: "ch03.ipynb", code:
`batch = torch.stack((inputs, inputs), dim=0)
print(batch.shape)

torch.manual_seed(123)
context_length = batch.shape[1]
ca = CausalAttention(d_in, d_out,
                     context_length, 0.0)

context_vecs = ca(batch)
print(context_vecs)
print("context_vecs.shape:",
      context_vecs.shape)`, out:
`torch.Size([2, 6, 3])

tensor([[[-0.4519,  0.2216],
         [-0.5874,  0.0058],
         [-0.6300, -0.0632],
         [-0.5675, -0.0843],
         [-0.5526, -0.0981],
         [-0.5299, -0.1081]],

        [[-0.4519,  0.2216],
         ...  (같은 입력이므로 동일)
         [-0.5299, -0.1081]]])
context_vecs.shape: torch.Size([2, 6, 2])`, check: "배치 안의 두 샘플이 같은 입력이라 출력도 같습니다. 드롭아웃 비율을 0.0으로 둔 이유도 결과를 재현 가능하게 보기 위해서입니다." },
    { type: "lab", id: "3-3", title: "코잘 마스크가 정말 미래를 막는지 검증", goal: "미래 토큰을 바꿔도 과거 위치의 출력이 변하지 않음을 실험으로 증명한다",
      steps: ["`CausalAttention(3, 2, 6, 0.0)` 객체를 시드 123으로 생성하고 `ca.eval()`", "원래 입력 `batch` 로 출력 `out1` 계산", "입력 복사본을 만들고 **마지막 토큰(step) 벡터만** 무작위 값으로 교체 → `out2` 계산", "위치 0~4의 출력은 `torch.allclose(out1[:, :5], out2[:, :5])` 가 True인지 확인", "위치 5 출력은 달라졌는지 확인", "마스크를 없앤 `SelfAttention_v2` 로 같은 실험을 하면 어떻게 되는지 비교"],
      check: ["코잘: 앞 5개 위치 출력 불변 (True)", "코잘: 마지막 위치만 변함", "마스크 없는 버전: 모든 위치 출력이 변함"],
      submit: "실험 코드 + 결과 해석 3줄",
      answer: "x2 = batch.clone(); x2[:, 5] = torch.rand(3)\n코잘 어텐션에서 위치 i의 출력은 위치 0..i의 키·값에만 의존하므로 앞 위치는 불변. SelfAttention_v2는 모든 위치가 마지막 토큰을 참조하므로 전부 변함. 이 성질 덕분에 훈련 시 한 시퀀스에서 모든 위치의 다음 토큰 예측을 동시에 할 수 있습니다." },

    { type: "section", num: "5", title: "멀티 헤드 어텐션", desc: "3.6절 · 헤드 쌓기와 가중치 분할로 효율적으로 구현하기" },
    { type: "bullets", title: "왜 여러 개의 헤드가 필요한가", lead: "하나의 어텐션은 하나의 '관점'만 학습합니다. 헤드를 여러 개 두면 **문법 관계, 지시 대상, 위치 관계** 등 서로 다른 패턴을 동시에 포착할 수 있습니다.", bullets: [
      "각 헤드는 **서로 다른 W_q, W_k, W_v** 를 가짐",
      "헤드별 출력(문맥 벡터)을 마지막 차원으로 **이어 붙임 (concat)**",
      "GPT-2 small: 12개 헤드 × 헤드 차원 64 = 768",
      "구현 1 (`MultiHeadAttentionWrapper`): CausalAttention 객체를 리스트로 쌓아 순차 실행 → 이해하기 쉬움",
      "구현 2 (`MultiHeadAttention`): 큰 행렬 하나로 투영한 뒤 **헤드 수로 쪼개** 한 번에 계산 → 실전용",
    ], side: { title: "출력 차원", big: "d_out × h", text: ["Wrapper: 헤드당 d_out=2, 헤드 2개 → 출력 4차원", "효율 버전: 전체 d_out=2를 헤드 2개가 나눔 → head_dim=1, 출력 2차원"] } },
    { type: "codeout", title: "3.6.1 MultiHeadAttentionWrapper", file: "ch03.ipynb", code:
`class MultiHeadAttentionWrapper(nn.Module):

    def __init__(self, d_in, d_out, context_length,
                 dropout, num_heads, qkv_bias=False):
        super().__init__()
        self.heads = nn.ModuleList(
            [CausalAttention(d_in, d_out, context_length,
                             dropout, qkv_bias)
             for _ in range(num_heads)]
        )

    def forward(self, x):
        return torch.cat([head(x) for head in self.heads],
                         dim=-1)

torch.manual_seed(123)
context_length = batch.shape[1] # 토큰 개수
d_in, d_out = 3, 2
mha = MultiHeadAttentionWrapper(
    d_in, d_out, context_length, 0.0, num_heads=2)
context_vecs = mha(batch)
print("context_vecs.shape:", context_vecs.shape)`, out:
`tensor([[[-0.4519,  0.2216,  0.4772,  0.1063],
         [-0.5874,  0.0058,  0.5891,  0.3257],
         [-0.6300, -0.0632,  0.6202,  0.3860],
         [-0.5675, -0.0843,  0.5478,  0.3589],
         [-0.5526, -0.0981,  0.5321,  0.3428],
         [-0.5299, -0.1081,  0.5077,  0.3493]],
        [[...  같은 값  ...]]])
context_vecs.shape: torch.Size([2, 6, 4])

← 앞 2열: 헤드 1 (CausalAttention 결과와 동일)
← 뒤 2열: 헤드 2`, split: 6.4, check: "`nn.ModuleList` 를 써야 내부 헤드의 파라미터가 모델에 등록됩니다. 일반 파이썬 리스트를 쓰면 `model.parameters()` 에 나타나지 않아 학습되지 않습니다." },
    { type: "code", title: "3.6.2 MultiHeadAttention: 가중치 분할 버전", file: "ch03.ipynb  (4장 previous_chapters.py 에 그대로 포함)", code:
`class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert (d_out % num_heads == 0), "d_out은 num_heads로 나누어 떨어져야 합니다"
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads # 원하는 출력 차원에 맞도록 투영 차원을 낮춥니다.
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)  # Linear 층을 사용해 헤드의 출력을 결합합니다.
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        keys = self.W_key(x) # 크기: (b, num_tokens, d_out)
        queries = self.W_query(x)
        values = self.W_value(x)

        # (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        # 전치: (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        attn_scores = queries @ keys.transpose(2, 3)  # 각 헤드에 대해 점곱을 수행합니다.
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 크기: (b, num_tokens, num_heads, head_dim)
        context_vec = (attn_weights @ values).transpose(1, 2)

        # 헤드를 결합합니다. self.d_out = self.num_heads * self.head_dim
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec) # optional projection
        return context_vec`, points: [
      "**큰 행렬 하나**(d_in→d_out)로 투영 후 `view` 로 헤드를 나눔",
      "`transpose(1, 2)`: 헤드 차원을 앞으로 → 헤드별 행렬 곱을 배치처럼 한 번에",
      "`transpose(2, 3)`: 키의 마지막 두 축 전치 (K^T)",
      "`contiguous()`: 전치로 흩어진 메모리를 연속으로 만들어야 `view` 가능",
      "`out_proj`: 헤드 결과를 섞는 출력 투영층 (GPT-2에 존재)",
    ], points2: [
      "각 단계의 텐서 크기를 다음 슬라이드의 그림과 대조하세요",
      "헤드 수만큼 반복문을 돌지 않으므로 GPU 효율이 높음",
      "`head_dim = d_out // num_heads`",
      "출력 크기는 입력과 같은 `(b, num_tokens, d_out)`",
    ] },
    { type: "shapes", title: "멀티 헤드 어텐션 텐서 크기 추적", lead: "GPT-2 small 설정 예: b=2, num_tokens=4, d_in=d_out=768, num_heads=12, head_dim=64", flow: [
      { op: "W_query(x)", shape: "(2, 4, 768)" },
      { op: ".view", shape: "(2, 4, 12, 64)" },
      { op: ".transpose(1,2)", shape: "(2, 12, 4, 64)" },
      { op: "Q @ Kᵀ", shape: "(2, 12, 4, 4)" },
      { op: "@ V → transpose", shape: "(2, 4, 12, 64)" },
      { op: ".view + out_proj", shape: "(2, 4, 768)" },
    ], points: [
      "어텐션 점수 `(b, heads, tokens, tokens)`: 헤드마다 독립적인 토큰×토큰 행렬",
      "토큰 수가 2배가 되면 점수 행렬은 4배 → 어텐션의 **O(n²)** 메모리 비용",
      "실습 3-4에서 이 크기들을 직접 출력해 확인합니다",
    ] },
    { type: "codeout", title: "3.6.2 실행 결과와 배치 행렬 곱 확인", file: "ch03.ipynb", code:
`torch.manual_seed(123)
batch_size, context_length, d_in = batch.shape
d_out = 2
mha = MultiHeadAttention(d_in, d_out,
                         context_length, 0.0,
                         num_heads=2)
context_vecs = mha(batch)
print("context_vecs.shape:",
      context_vecs.shape)

# 4차원 텐서 행렬 곱 = 헤드별 행렬 곱
# (b, num_heads, num_tokens, head_dim) = (1, 2, 3, 4)
a = torch.rand(1, 2, 3, 4)
res = a @ a.transpose(2, 3)
first = a[0, 0] @ a[0, 0].T
print(torch.allclose(res[0, 0], first))`, out:
`tensor([[[0.3190, 0.4858],
         [0.2943, 0.3897],
         [0.2856, 0.3593],
         [0.2693, 0.3873],
         [0.2639, 0.3928],
         [0.2575, 0.4028]],
        [[... 같은 값 ...]]])
context_vecs.shape: torch.Size([2, 6, 2])

True`, check: "`@` 연산자는 앞쪽 차원을 **배치로 취급**하고 마지막 두 차원끼리 행렬 곱을 합니다. 덕분에 반복문 없이 모든 헤드를 동시에 계산합니다." },
    { type: "fill", id: "3-4", title: "멀티 헤드 forward 빈칸 채우기", desc: "핵심 줄만 지운 forward 메서드입니다. 크기 주석을 단서로 빈칸을 채우고 원본과 출력이 같은지 확인하세요.", code:
`def forward(self, x):
    b, num_tokens, d_in = x.shape
    q = self.W_query(x)                 # (b, T, d_out)
    k = self.W_key(x)
    v = self.W_value(x)

    q = q.view(b, num_tokens, ____, ____).transpose(1, 2)   # (A)
    k = k.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
    v = v.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

    scores = q @ k.transpose(____, ____)  # (B) (b, h, T, T)
    mask = self.mask.bool()[:num_tokens, :num_tokens]
    scores.masked_fill_(mask, ____)       # (C)
    w = torch.softmax(scores / ____, dim=-1)    # (D)
    w = self.dropout(w)

    ctx = (w @ v).transpose(1, 2)               # (b, T, h, hd)
    ctx = ctx.____().view(b, num_tokens, ____)  # (E), (F)
    return self.out_proj(ctx)`, hints: ["(A) 헤드 수와 헤드 차원", "(B) 키의 마지막 두 축", "(C) 소프트맥스 후 0이 되는 값", "(D) 헤드 차원의 제곱근", "(E) 메모리를 연속으로", "(F) 헤드를 다시 합친 차원", "검증: 시드 123에서 원본 클래스와 `torch.allclose` 가 True"],
      answer: "(A) self.num_heads, self.head_dim\n(B) 2, 3\n(C) -torch.inf\n(D) k.shape[-1]**0.5 (또는 self.head_dim**0.5)\n(E) contiguous\n(F) self.d_out" },
    { type: "lab", id: "3-5", title: "GPT-2 규모 멀티 헤드 어텐션 분석", goal: "실제 GPT-2 small 크기의 어텐션 모듈을 만들고 파라미터 수와 속도를 비교한다",
      steps: ["`MultiHeadAttention(768, 768, 1024, 0.0, num_heads=12)` 생성", "`sum(p.numel() for p in mha.parameters())` 로 파라미터 수 계산 후 손 계산과 비교 (W_q,W_k,W_v: 768×768 ×3, out_proj: 768×768+768)", "`MultiHeadAttentionWrapper(768, 64, 1024, 0.0, 12)` 와 파라미터 수 비교 (out_proj 차이)", "입력 `torch.rand(8, 256, 768)` 로 두 모듈의 forward 시간을 `time.perf_counter` 로 10회 평균 측정", "num_tokens 를 128, 256, 512, 1024로 늘려 시간 증가 추세 기록"],
      check: ["MHA 파라미터 = 2,360,064", "Wrapper와 차이 = out_proj 파라미터 590,592", "토큰 수 증가에 따른 시간 추세 표 작성"],
      submit: "파라미터 비교 + 시간 측정 표",
      answer: "MHA: 3×768×768 = 1,769,472 + out_proj 768×768+768 = 590,592 → 2,360,064\nWrapper(헤드 12개, 헤드당 768→64): 12×3×768×64 = 1,769,472 (out_proj 없음)\n효율 버전이 보통 더 빠르며, 토큰 수가 2배일 때 시간이 2~4배로 증가(어텐션 O(n²) + 선형층 O(n))." },
    { type: "lab", id: "3-6", title: "어텐션 가중치 히트맵 시각화", goal: "코잘 어텐션 가중치를 히트맵으로 그려 마스크 구조와 헤드별 차이를 눈으로 확인한다",
      steps: ["MultiHeadAttention의 forward를 복사해 `attn_weights` 도 함께 반환하는 `forward_with_weights` 작성", "tiktoken으로 `\"Every effort moves you forward\"` 를 토큰화하고 `nn.Embedding(50257, 64)` 로 임베딩", "`num_heads=4, d_out=64` 모듈에 넣어 가중치 `(1, 4, T, T)` 얻기", "`plt.subplots(1, 4)` 로 헤드별 히트맵, 축에 토큰 문자열 표시", "학습 전이라 패턴이 무작위임을 확인하고, 5장 사전 훈련 후 다시 그려 볼 계획 메모"],
      check: ["대각선 위가 모두 0 (검은색)", "첫 행은 항상 [1, 0, 0, ...]", "헤드마다 다른 분포"],
      submit: "히트맵 이미지 + 관찰 메모",
      answer: "plt.imshow(w[0, h].detach(), cmap='viridis'); plt.xticks(range(T), tokens, rotation=90). 첫 토큰은 자기 자신만 볼 수 있어 가중치 1. 무작위 초기화 상태에서는 하삼각 영역이 거의 균등 분포에 가까움." },
    { type: "trouble", rows: [
      ["`RuntimeError: mat1 and mat2 shapes cannot be multiplied`", "행렬 곱 차원 불일치", "각 단계에서 `.shape` 출력, 전치 축 확인"],
      ["`RuntimeError: view size is not compatible...`", "transpose 후 비연속 메모리에 view", "`.contiguous().view(...)` 또는 `.reshape(...)`"],
      ["`AssertionError: d_out은 num_heads로...`", "d_out % num_heads != 0", "예: 768/12, 64/4 처럼 나누어떨어지게"],
      ["softmax 결과에 `nan`", "한 행 전체가 `-inf` 로 마스킹됨", "마스크 방향(`triu`, `diagonal=1`) 확인"],
      ["실행할 때마다 결과가 다름", "드롭아웃 활성 또는 시드 미설정", "`torch.manual_seed`, `model.eval()`, dropout=0.0"],
      ["`keys.T` 경고/오류 (3차원)", "배치 텐서에 `.T` 사용", "`keys.transpose(1, 2)` 사용"],
    ] },
    { type: "quiz", qs: [
      { q: "어텐션 점수를 `√d_k` 로 나누는 이유는?", a: "점곱 값이 차원에 비례해 커져 소프트맥스가 포화되고 그레이디언트가 작아지는 것을 막기 위해" },
      { q: "코잘 마스크에서 `-inf` 를 쓰는 이유는?", a: "소프트맥스에서 exp(-inf)=0이 되어 마스킹 위치의 가중치가 정확히 0이 되고 나머지가 자동으로 정규화되므로" },
      { q: "`register_buffer` 로 마스크를 등록하는 이점은?", a: "학습되지 않는 텐서지만 model.to(device), state_dict에 함께 포함되어 장치 불일치 오류가 없음" },
      { q: "d_out=768, num_heads=12 일 때 head_dim과 어텐션 점수 텐서 크기(b=1, T=10)는?", a: "head_dim=64, 점수 크기 (1, 12, 10, 10)" },
      { q: "드롭아웃 비율 0.5에서 살아남은 값이 2배가 되는 이유는?", a: "기댓값(평균 크기)을 훈련과 추론에서 동일하게 유지하기 위한 스케일 보정 (1/(1-p))" },
      { q: "`nn.ModuleList` 대신 파이썬 리스트를 쓰면 생기는 문제는?", a: "하위 모듈의 파라미터가 등록되지 않아 optimizer에 전달되지 않고 .to(device)도 적용되지 않음" },
    ] },
    { type: "summary", items: [
      "셀프 어텐션 = 점곱 → 소프트맥스 → 가중합으로 문맥 벡터 계산",
      "학습 가능한 W_q, W_k, W_v 로 쿼리·키·값 투영",
      "스케일드 점곱: 점수를 `√d_k` 로 나눠 안정적 학습",
      "코잘 마스크: 미래 위치 점수를 `-inf` 로 → 다음 토큰 예측 가능",
      "드롭아웃: 훈련 중 어텐션 가중치 일부를 무작위로 제거",
      "멀티 헤드: view/transpose로 헤드를 나눠 병렬 계산 + out_proj",
    ], next: "4장에서는 MultiHeadAttention에 층 정규화, GELU 피드포워드, 숏컷 연결을 더해 트랜스포머 블록을 만들고 12층 GPT 모델을 완성합니다." },
    { type: "homework", items: [
      { h: "효율적인 MHA 비교", t: ["보너스 `Chapter03/02_bonus_efficient-multihead-attention` 실행", "`torch.nn.functional.scaled_dot_product_attention` 버전과 속도 비교"] },
      { h: "버퍼 이해", t: ["보너스 `Chapter03/03_understanding-buffers` 실행", "buffer 없이 마스크를 속성으로 두면 GPU 이동 시 어떤 오류가 나는지 재현"] },
      { h: "어텐션 복잡도 보고서", t: ["문맥 길이 1K, 8K, 128K 일 때 어텐션 점수 행렬 메모리(float16)를 계산", "긴 문맥 LLM이 쓰는 기법 1가지 조사"] },
    ] },
    { type: "credits" },
  ],
};
