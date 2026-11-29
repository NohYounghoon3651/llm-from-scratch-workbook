# 부록 E LoRA를 사용한 파라미터 효율적인 미세 튜닝 — 정답과 해설 (강사용)

> 학생 배포 전 확인하세요. 수치 정답은 tools/verify 로 검증했습니다.

## 개인 실습

### 실습 E-1. LoRA 가중치 병합(merge) 구현

```text
nn.Linear는 y = x W^T + b 이므로 LoRA 보정 alpha*(x@A@B) 를 반영하려면 W += (alpha*A@B).T. LoRA 파라미터 2.67M × 4바이트 ≈ 10.7MB, 전체 모델은 수백 MB. 작업별 어댑터만 배포 가능.
```

### 실습 E-2. rank와 alpha 하이퍼파라미터 탐색

```text
이 작업은 쉬워서 rank 1~4로도 90%대가 나오는 경우가 많음. alpha가 너무 크면 초기 업데이트가 커져 손실이 튈 수 있음. alpha/rank 스케일링은 rank 변경 시 유효 학습률을 일정하게 유지하는 효과.
```

### 실습 E-3. 적용 위치 비교: 어디에 LoRA를 붙일까

```text
B는 파라미터가 가장 적음(12층×2×24,576 = 589,824 + 헤드 처리). C는 헤드를 직접 학습해 수렴이 빠를 수 있음. 7장에 LoRA 적용 시 옵티마이저 상태가 LoRA 파라미터에만 생겨 GPU 메모리가 크게 줄어듦.
```

## 연습문제

### 연습 E-F. 어디에 LoRA 를 붙일까

W_q, W_v 만: 12 × 2 × 24,576 = 589,824. 모든 Linear: 2,654,208. 원 논문은 q, v 만으로도 좋은 결과를 보고했고, 최근에는 모든 Linear 에 붙이는 경우도 많음.

### 연습 E-A. LoRA 파라미터 손계산

16 × (768 + 3072) = 61,440개, 원래 2,359,296 대비 2.6%

### 연습 E-B. 기준선 기록

LoRA 를 붙여도 B=0 이라 출력이 바뀌지 않으므로, 같은 시드·같은 헤드 초기화라면 6장 헤드 교체 직후와 같은 정확도가 나옵니다(약 46~48%).

### 연습 E-G. LoRA 만 저장하기

sd = {k: v for k, v in model.state_dict().items() if 'lora' in k or 'out_head' in k}; torch.save(sd, 'lora_adapter.pth'). 크기 ≈ 2.67M × 4바이트 ≈ 10MB vs 전체 ≈ 500MB.

### 연습 E-H. 개념 확인

② ③ 이 옳음. ① 원래 가중치는 고정 ④ merge 하면 일반 Linear 하나라 추가 지연이 없음.

### 연습 E-C. merge 구현

delta = layer.lora.alpha * (layer.lora.A @ layer.lora.B); merged = layer.linear.weight.data + delta.T; new = nn.Linear(in, out); new.weight.data = merged; new.bias.data = layer.linear.bias.data. 확인: torch.allclose(new(x), layer(x))

### 연습 E-D. 랭크 실험

평가: 표 정리, r 이 커질수록 파라미터·시간 증가, 정확도는 작은 r 에서도 비슷하게 높을 수 있음(이 과제는 쉬움)을 관찰·설명.

### 연습 E-E. 종합: 7장에 LoRA 적용

모델 로드 후 모든 파라미터 requires_grad=False → replace_linear_with_lora(model, rank=16, alpha=16) → 옵티마이저에 학습 가능한 파라미터만 전달. 기울기·AdamW 상태가 LoRA 파라미터만큼만 필요해 메모리가 크게 줄어듭니다(가중치 자체 메모리는 그대로).

## 확인 퀴즈

1. LoRA에서 B를 0으로 초기화하는 이유는?
   - **정답:** 훈련 시작 시 LoRA 출력이 0이 되어 사전 훈련 모델과 완전히 같은 동작에서 출발하기 위해

2. 768×768 Linear에 r=8 LoRA를 붙이면 학습 파라미터 수는?
   - **정답:** 768×8 + 8×768 = 12,288

3. 동결과 LoRA 추가의 올바른 순서는?
   - **정답:** 먼저 모든 파라미터 동결 → 그다음 LoRA 층 추가 (새 A·B만 requires_grad=True)

4. LoRA 가중치를 병합할 때 전치가 필요한 이유는?
   - **정답:** nn.Linear 가중치는 (out, in) 형태이고 A@B는 (in, out) 형태이기 때문

5. LoRA의 저장·배포상의 이점은?
   - **정답:** 작업별로 수 MB의 A·B만 저장해 하나의 기반 모델에 교체하며 사용 가능

6. 이 부록의 LoRA 분류기가 6장보다 정확도가 비슷하거나 높은데도 실무에서 고려할 단점은?
   - **정답:** 모든 층에 추가 연산이 붙어 병합 전 추론이 느려지고, 적용 위치·rank·alpha 하이퍼파라미터 튜닝이 필요
