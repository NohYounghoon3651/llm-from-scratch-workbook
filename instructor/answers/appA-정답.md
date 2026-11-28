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
