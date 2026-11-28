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
