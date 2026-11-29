# 3장 어텐션 메커니즘 구현하기 — 슬라이드 코드 실행 스크립트 (tools/docs/gen.js 로 생성, 직접 수정 금지)
# 슬라이드와 같은 순서로 실행합니다. 장 폴더의 실습 준비 슬라이드대로 파일을 복사한 작업 폴더에서 실행하세요.
# 빈칸 채우기 슬라이드는 주석으로만 넣었습니다 (workbook/ch03-워크시트.md 참고).

# %% 3.3.1 예제 입력: 6개 토큰, 3차원 임베딩
import torch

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
print(attn_scores_2)

# %% 3.3.1 소프트맥스 정규화와 문맥 벡터
# 단순 정규화 (합으로 나누기)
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
print(context_vec_2)

# %% 3.3.2 모든 토큰에 대해 행렬 곱으로 계산
# for 루프 대신 행렬 곱 한 번
attn_scores = inputs @ inputs.T
print(attn_scores)

attn_weights = torch.softmax(attn_scores, dim=-1)
print("모든 행의 합:", attn_weights.sum(dim=-1))

all_context_vecs = attn_weights @ inputs
print(all_context_vecs)

# %% 3.4.1 W_q, W_k, W_v 로 투영하기
x_2 = inputs[1]          # 두 번째 입력 원소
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
print(attn_scores_2)

# %% 3.4.1 스케일링과 문맥 벡터
d_k = keys.shape[1]
attn_weights_2 = torch.softmax(
    attn_scores_2 / d_k**0.5, dim=-1)
print(attn_weights_2)

context_vec_2 = attn_weights_2 @ values
print(context_vec_2)

# %% 3.4.2 SelfAttention_v1 → v2
import torch.nn as nn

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
print(sa_v2(inputs))     # 3.5절에서 sa_v2 를 재사용합니다

# %% 3.5.1 방법 1: 소프트맥스 후 마스킹 + 재정규화
queries = sa_v2.W_query(inputs)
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
print(masked_simple_norm)

# %% 3.5.1 방법 2: -inf 마스킹 (실제 구현 방식)
mask = torch.triu(
    torch.ones(context_length, context_length),
    diagonal=1)
masked = attn_scores.masked_fill(
    mask.bool(), -torch.inf)
print(masked)

attn_weights = torch.softmax(
    masked / keys.shape[-1]**0.5, dim=-1)
print(attn_weights)

# %% 3.5.2 드롭아웃으로 추가 마스킹
torch.manual_seed(123)
dropout = torch.nn.Dropout(0.5)  # 50% 드롭아웃 비율
example = torch.ones(6, 6)
print(dropout(example))

torch.manual_seed(123)
print(dropout(attn_weights))

# %% 3.5.3 CausalAttention 클래스
class CausalAttention(nn.Module):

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
        return context_vec

# %% 3.5.3 CausalAttention 실행
batch = torch.stack((inputs, inputs), dim=0)
print(batch.shape)

torch.manual_seed(123)
context_length = batch.shape[1]
ca = CausalAttention(d_in, d_out,
                     context_length, 0.0)

context_vecs = ca(batch)
print(context_vecs)
print("context_vecs.shape:",
      context_vecs.shape)

# %% 3.6.1 MultiHeadAttentionWrapper
class MultiHeadAttentionWrapper(nn.Module):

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
print("context_vecs.shape:", context_vecs.shape)

# %% 3.6.2 MultiHeadAttention: 가중치 분할 버전
class MultiHeadAttention(nn.Module):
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
        return context_vec

# %% 3.6.2 실행 결과와 배치 행렬 곱 확인
torch.manual_seed(123)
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
print(torch.allclose(res[0, 0], first))

# %% [빈칸 실습] 멀티 헤드 forward 빈칸 채우기
# def forward(self, x):
#     b, num_tokens, d_in = x.shape
#     q = self.W_query(x)                 # (b, T, d_out)
#     k = self.W_key(x)
#     v = self.W_value(x)
# 
#     q = q.view(b, num_tokens, ____, ____).transpose(1, 2)   # (A)
#     k = k.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
#     v = v.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
# 
#     scores = q @ k.transpose(____, ____)  # (B) (b, h, T, T)
#     mask = self.mask.bool()[:num_tokens, :num_tokens]
#     scores.masked_fill_(mask, ____)       # (C)
#     w = torch.softmax(scores / ____, dim=-1)    # (D)
#     w = self.dropout(w)
# 
#     ctx = (w @ v).transpose(1, 2)               # (b, T, h, hd)
#     ctx = ctx.____().view(b, num_tokens, ____)  # (E), (F)
#     return self.out_proj(ctx)

# %% 종합: 버그 찾기
attn_scores = queries @ keys.T
attn_scores.masked_fill(mask.bool(), -torch.inf)
attn_weights = torch.softmax(attn_scores / keys.shape[-1], dim=0)
context = attn_weights @ values
