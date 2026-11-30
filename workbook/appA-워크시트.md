# 부록 A 파이토치 소개 — 워크시트

> 텐서, 자동 미분, nn.Module, Dataset/DataLoader, 훈련 루프, GPU와 다중 GPU 훈련까지 본문 실습에 필요한 파이토치 기초를 다집니다

이름: ________  학번: ________  제출일: ________

## 개인 실습

### 실습 A-1. 텐서 조작 드릴 10문제

**목표** 본문 코드에 자주 나오는 텐서 연산을 손에 익힌다

**단계**

1. `x = torch.arange(24)` 를 `(2, 3, 4)` 로 변형
1. 마지막 두 축을 전치해 `(2, 4, 3)` 만들기 (`transpose(1, 2)`)
1. 전치한 텐서에 `view(2, 12)` 시도 → 오류 메시지 기록 → `contiguous()` 로 해결
1. `x.unsqueeze(0)`, `x.squeeze()` 로 차원 추가·제거 후 shape 출력
1. `(2, 3, 4) @ (2, 4, 5)` 배치 행렬 곱 결과 크기 예측 후 확인
1. `(8, 4, 256) + (4, 256)` 브로드캐스팅 결과 크기 확인
1. `torch.tril(torch.ones(4, 4))` 와 `torch.triu(..., diagonal=1)` 출력 비교
1. `x.mean(dim=-1, keepdim=True)` 와 `keepdim=False` 크기 비교
1. `torch.cat` 과 `torch.stack` 차이를 같은 두 텐서로 확인
1. `torch.topk`, `torch.argmax` 로 최댓값 위치 찾기

**확인 기준**

- [ ] 10문항 모두 실행 결과 기록
- [ ] 각 연산이 본문 몇 장에서 쓰이는지 메모
- [ ] 오류 메시지와 해결법 기록

**제출물** `labA-1.ipynb`

**결과·해석**

> 

### 실습 A-2. 자동 미분을 손으로 검증하기

**목표** 연쇄 법칙으로 직접 구한 도함수가 autograd 결과와 같음을 확인한다

**단계**

1. BCE + 시그모이드의 도함수가 `∂L/∂z = a − y` 임을 이용
1. `∂L/∂w1 = (a − y) · x1`, `∂L/∂b = (a − y)` 를 손(또는 파이썬 계산)으로 구하기
1. autograd 결과(-0.0898, -0.0817)와 비교
1. `loss.backward()` 를 두 번 호출하면 `.grad` 가 어떻게 되는지 확인 (`retain_graph=True` 필요)
1. `with torch.no_grad():` 안에서 같은 계산을 하면 `loss.requires_grad` 가 무엇인지 확인

**확인 기준**

- [ ] 수식 결과와 autograd 일치
- [ ] 두 번 backward 시 그레이디언트가 2배로 누적됨을 관찰
- [ ] no_grad 안에서는 그래프가 만들어지지 않음을 확인

**제출물** 계산 과정 + 코드

**결과·해석**

> 

### 실습 A-3. 2차원 분류기 훈련과 결정 경계 그리기

**목표** 부록 A의 모든 요소를 사용해 새로운 데이터셋으로 분류기를 처음부터 훈련한다

**단계**

1. `sklearn.datasets.make_moons(n_samples=500, noise=0.2, random_state=0)` 로 데이터 생성 (없으면 `uv pip install scikit-learn`)
1. 80/20 분할 → `ToyDataset`, `DataLoader(batch_size=32)` 구성
1. `NeuralNetwork(2, 2)` 를 SGD lr=0.1, 50 에포크 훈련 (에포크마다 평균 손실 기록)
1. `torch.optim.AdamW(lr=0.01)` 로 바꿔 같은 실험 → 손실 곡선 비교
1. 격자점 `torch.meshgrid` 로 결정 경계를 `plt.contourf` 로 시각화
1. 훈련·테스트 정확도와 최종 모델 `moons.pth` 저장

**확인 기준**

- [ ] 테스트 정확도 95% 이상
- [ ] SGD vs AdamW 손실 곡선 비교 그래프
- [ ] 결정 경계 그림

**제출물** 노트북 + 그림 2장

**결과·해석**

> 

### 실습 A-4. CPU vs GPU 훈련 속도 교차점 찾기

**목표** 모델·배치 크기에 따라 GPU가 유리해지는 지점을 실험으로 찾는다

**단계**

1. `NeuralNetwork` 를 은닉층 크기 `h` 를 인자로 받도록 수정 (30, 20 → h, h)
1. h ∈ {16, 256, 2048}, batch ∈ {8, 256} 조합 6개를 만든다
1. 무작위 데이터 10,000개로 1 에포크 훈련 시간을 CPU·GPU에서 각각 측정 (`torch.cuda.synchronize()` 사용)
1. 결과를 표로 정리하고 GPU 속도 향상 배율 계산
1. Colab T4 또는 로컬 GPU 중 하나에서 수행 (GPU 없는 학생은 Colab)

**확인 기준**

- [ ] 6개 조합 × 2장치 시간 표
- [ ] 작은 모델에서는 GPU 이점이 작거나 없음을 확인
- [ ] 큰 모델·큰 배치에서 큰 속도 향상

**제출물** 시간 표 + 해석

**결과·해석**

> 

## 연습문제

### 연습 A-G. view 와 reshape

- x = torch.arange(6).view(2, 3) 에 x.T.view(6) 을 하면 어떤 오류가 나나요? 해결 방법 두 가지는?

힌트: 연속(contiguous) 메모리

풀이:

> 

### 연습 A-A. 모양 맞히기

- a = torch.ones(4, 1), b = torch.ones(3) 일 때 a + b, a @ b.unsqueeze(0), torch.cat([a, a], dim=0) 의 모양은?

힌트: 브로드캐스팅, 행렬 곱 규칙

풀이:

> 

### 연습 A-H. 그래프 끊기

- 훈련 손실을 리스트에 기록할 때 `losses.append(loss)` 대신 `losses.append(loss.item())` 을 써야 하는 이유는?

힌트: 그래프가 계속 남음

풀이:

> 

### 연습 A-B. 기울기 손계산

- L = (w·x − y)², x=2, y=1, w=0.75 일 때 ∂L/∂w 를 손으로 구하고, 파이토치 코드로 확인하세요.

힌트: 2(wx − y)·x

풀이:

> 

### 연습 A-K. drop_last 효과

- 샘플 5개, batch_size=2 일 때 drop_last=True 와 False 의 배치 수와 마지막 배치 크기는?

힌트: 5 = 2+2+1

풀이:

> 

### 연습 A-C. 파라미터 세기

- 입력 768 → 3072 → 768 인 2층 MLP(편향 포함)의 파라미터 수는? 이것이 4장의 무엇과 같은가요?

힌트: 4장 FeedForward

풀이:

> 

### 연습 A-I. 정확도 함수 작성

- 모델과 DataLoader 를 받아 정확도를 반환하는 compute_accuracy 를 직접 작성하세요. 6장의 calc_accuracy_loader 와 무엇이 같은가요?

힌트: argmax, ==, sum

풀이:

> 

### 연습 A-D. 훈련 루프 버그

- 다음 루프의 문제를 찾으세요.

```python
for x, y in train_loader:
    logits = model(x)
    loss = F.cross_entropy(logits, y)
    loss.backward()
    optimizer.step()
```

힌트: 매 스텝 빠진 한 줄

풀이:

> 

### 연습 A-J. GPU 속도 비교 실험

- Colab 에서 크기 1000, 2000, 4000 정사각 행렬 곱을 CPU 와 GPU 로 각각 10번 실행해 평균 시간을 표로 만드세요.

힌트: torch.cuda.synchronize() 로 정확히 측정

풀이:

> 

### 연습 A-N. 부록 A 자기 점검

- ① requires_grad 의 의미 ② zero_grad 가 필요한 이유 ③ view 와 reshape 차이 ④ DataLoader 의 shuffle 을 검증 로더에서 끄는 이유 를 한 줄씩 답하세요.

힌트: 부록 A 치트시트

풀이:

> 

### 연습 A-E. 장치 불일치 오류

- 'Expected all tensors to be on the same device' 오류가 났습니다. 확인할 곳 세 가지는?

힌트: 모델, 입력, 타깃

풀이:

> 

### 연습 A-L. 개념 확인 퀴즈

- ① model.eval() 이 바꾸는 것 두 가지 ② torch.no_grad() 의 효과 ③ state_dict 에 들어 있는 것 ④ cross_entropy 에 로짓을 그대로 넣는 이유 를 한 줄씩 답하세요.

힌트: 드롭아웃, 배치 정규화

풀이:

> 

### 연습 A-M. 종합: 손글씨 숫자 분류 미니 프로젝트

- torchvision 의 MNIST 데이터로 784 → 128 → 10 MLP 를 훈련해 테스트 정확도 95% 이상을 달성하세요.
- 훈련 곡선, 하이퍼파라미터, CPU/GPU 시간을 보고서로 제출하세요.

힌트: transforms.ToTensor, x.view(-1, 784) / Adam, lr=1e-3, 3~5 에포크

풀이:

> 

### 연습 A-F. 종합: XOR 문제

- 입력 (0,0),(0,1),(1,0),(1,1) → 출력 0,1,1,0 인 XOR 을 2층 MLP 로 학습시키세요.
- 은닉층이 없는 모델로는 왜 풀 수 없는지 설명하세요.

힌트: 은닉 4, ReLU, 1,000 에포크

풀이:

> 

## 확인 퀴즈

1. `torch.tensor(arr)` 와 `torch.from_numpy(arr)` 의 차이는?

   답: 

2. `loss.backward()` 후 `.grad` 를 초기화하지 않으면?

   답: 

3. `NeuralNetwork(50, 3)` 의 파라미터가 2,213개인 계산은?

   답: 

4. `drop_last=True` 를 쓰는 이유는?

   답: 

5. 추론 시 `torch.no_grad()` 를 쓰는 이유는?

   답: 

6. DDP에서 각 GPU의 모델 가중치가 항상 같게 유지되는 원리는?

   답: 
