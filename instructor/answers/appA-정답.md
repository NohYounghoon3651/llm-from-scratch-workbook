# 부록 A 파이토치 소개 — 정답과 해설 (강사용)

> 학생 배포 전 확인하세요. 수치 정답은 tools/verify 로 검증했습니다.

## 개인 실습

### 실습 A-1. 텐서 조작 드릴 10문제

```text
3번 오류: 'view size is not compatible with input tensor's size and stride'. 5번: (2,3,5). 6번: (8,4,256). 9번: cat은 기존 축으로 이어 붙임(차원 수 유지), stack은 새 축 생성. 사용처: transpose/view 3장, unsqueeze 4·5장, tril/triu 3장, keepdim 4장 LayerNorm, cat 4장 생성, stack 2·7장, topk 5장.
```

### 실습 A-2. 자동 미분을 손으로 검증하기

```text
a = sigmoid(2.42) ≈ 0.9183, a−y = −0.0817 → ∂L/∂b = −0.0817, ∂L/∂w1 = −0.0817×1.1 = −0.0898. 누적: 두 번째 backward 후 −0.1796, −0.1634. no_grad 안에서는 requires_grad=False → 평가·생성 시 메모리 절약 (5장 generate).
```

### 실습 A-3. 2차원 분류기 훈련과 결정 경계 그리기

```text
moons 데이터는 비선형이라 은닉층(ReLU)이 필수. AdamW가 보통 더 빠르게 수렴. meshgrid: xx, yy = torch.meshgrid(torch.linspace(-2,3,200), torch.linspace(-1.5,2,200), indexing='xy'); grid = torch.stack([xx.ravel(), yy.ravel()], 1).
```

### 실습 A-4. CPU vs GPU 훈련 속도 교차점 찾기

```text
작은 h·작은 batch에서는 커널 실행·데이터 전송 오버헤드 때문에 GPU가 느리거나 비슷. h=2048, batch=256에서 수십 배 향상이 흔함 → LLM이 GPU를 필요로 하는 이유.
```

## 연습문제

### 연습 A-G. view 와 reshape

전치 텐서는 메모리가 연속이 아니라 view 가 RuntimeError 를 냅니다. 해결: x.T.contiguous().view(6) 또는 x.T.reshape(6). 3장 MultiHeadAttention 의 .contiguous() 가 같은 이유.

### 연습 A-A. 모양 맞히기

a + b → [4, 3] (브로드캐스팅), a @ b.unsqueeze(0) → [4, 1]·[1, 3] = [4, 3], torch.cat([a, a], dim=0) → [8, 1]

### 연습 A-H. 그래프 끊기

loss 텐서를 그대로 저장하면 계산 그래프 참조가 남아 메모리가 계속 늘어납니다. .item() 은 파이썬 숫자만 꺼내 그래프와 분리합니다.

### 연습 A-B. 기울기 손계산

wx − y = 0.5, ∂L/∂w = 2 × 0.5 × 2 = 2.0. 코드: w = torch.tensor(0.75, requires_grad=True); L = (w*2 - 1)**2; L.backward(); w.grad → tensor(2.)

### 연습 A-K. drop_last 효과

False: 3배치 (2, 2, 1). True: 2배치 (2, 2) — 크기 1 배치는 버림. 작은 배치는 기울기가 튀어 훈련을 불안정하게 만들 수 있어 버리기도 함.

### 연습 A-C. 파라미터 세기

768×3072+3072 + 3072×768+768 = 4,722,432. GPT-2 small 블록 하나의 FeedForward 와 같은 크기.

### 연습 A-I. 정확도 함수 작성

model.eval(); correct=0; total=0; with torch.no_grad(): for x,y in loader: pred=model(x).argmax(dim=1); correct+=(pred==y).sum().item(); total+=len(y); return correct/total. 6장은 같은 방식에서 마지막 토큰 위치 출력을 쓴다는 점만 다름.

### 연습 A-D. 훈련 루프 버그

optimizer.zero_grad() 가 없어 기울기가 누적됩니다. loss.backward() 전에 호출해야 합니다.

### 연습 A-J. GPU 속도 비교 실험

평가: GPU 측정 시 synchronize 사용, 워밍업 실행 제외, 크기가 커질수록 GPU 이득이 커지는 경향을 설명하면 우수.

### 연습 A-N. 부록 A 자기 점검

① 해당 텐서의 기울기를 추적 ② 기울기가 누적되므로 매 스텝 초기화 ③ view 는 연속 메모리 필요, reshape 는 필요 시 복사 ④ 평가 결과를 매번 같게, 섞을 이유가 없음

### 연습 A-E. 장치 불일치 오류

① model.to(device) 호출 여부 ② 입력 배치 x.to(device) ③ 타깃 y.to(device). 3장처럼 마스크를 일반 속성으로 둔 경우 register_buffer 사용 여부도 확인.

### 연습 A-L. 개념 확인 퀴즈

① 드롭아웃 끄기, 배치 정규화가 이동 평균 사용(이 과목 모델엔 BN 없음) ② 계산 그래프를 만들지 않아 메모리·속도 절약 ③ 파라미터와 버퍼의 이름→텐서 사전 ④ 내부에서 log-softmax 를 안정적으로 계산하기 때문

### 연습 A-M. 종합: 손글씨 숫자 분류 미니 프로젝트

평가: 데이터 로더 구성, 모양 변환, 훈련 루프의 정확성(zero_grad·eval·no_grad), 결과 해석. 일반적으로 몇 에포크 안에 97% 안팎 달성.

### 연습 A-F. 종합: XOR 문제

은닉층 + 비선형이 있으면 100% 정확도 달성 가능. 은닉층 없는 선형 모델은 직선 하나로만 구분하므로 XOR(대각선 배치)을 분리할 수 없음.

## 확인 퀴즈

1. `torch.tensor(arr)` 와 `torch.from_numpy(arr)` 의 차이는?
   - **정답:** tensor는 복사, from_numpy는 메모리 공유(원본 변경이 반영됨)

2. `loss.backward()` 후 `.grad` 를 초기화하지 않으면?
   - **정답:** 다음 backward 결과가 기존 값에 누적되어 잘못된 방향으로 갱신됨

3. `NeuralNetwork(50, 3)` 의 파라미터가 2,213개인 계산은?
   - **정답:** 50·30+30 + 30·20+20 + 20·3+3 = 1530+620+63 = 2213

4. `drop_last=True` 를 쓰는 이유는?
   - **정답:** 크기가 작은 마지막 배치가 그레이디언트 추정을 불안정하게 만드는 것을 방지

5. 추론 시 `torch.no_grad()` 를 쓰는 이유는?
   - **정답:** 계산 그래프를 만들지 않아 메모리 사용과 연산을 줄이기 위해

6. DDP에서 각 GPU의 모델 가중치가 항상 같게 유지되는 원리는?
   - **정답:** backward 때 모든 GPU의 그레이디언트를 평균(all-reduce)하여 같은 업데이트를 적용하기 때문
