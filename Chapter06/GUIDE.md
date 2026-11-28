# 6장 텍스트 분류를 위한 미세 튜닝 — 학습 가이드

> 사전 훈련된 GPT-2에 분류 헤드를 달아 SMS 스팸 분류기로 미세 튜닝하고, 정확도 95% 이상을 달성합니다

교재: 6장 (6.1~6.8) · 노트북: 080421/ch06/01_main-chapter-code/ch06.ipynb · 소요: 6시간 (3회차) · GPU 1분 / CPU 약 10~20분

## 자료

| 자료 | 위치 |
|---|---|
| 슬라이드 (학생용) | [slides/Chapter06-slides.pptx](slides/Chapter06-slides.pptx) · [PDF](slides/Chapter06-slides.pdf) |
| 슬라이드 코드 스크립트 | [workbook/ch06_slides.py](workbook/ch06_slides.py) |
| 워크시트 | [../workbook/ch06-워크시트.md](../workbook/ch06-워크시트.md) |
| 원본 예제 코드 (길벗) | [01_main-chapter-code](01_main-chapter-code) |

## 학습 목표

1. **데이터 준비** — 불균형 데이터를 균형 맞추고, 훈련·검증·테스트로 분할하고, **패딩**으로 길이를 맞춘다
2. **모델 개조** — 출력층을 50,257 → **2개 클래스**로 바꾸고 일부 층만 학습하도록 동결한다
3. **손실과 정확도** — **마지막 토큰의 로짓**으로 분류 손실과 정확도를 계산한다
4. **미세 튜닝과 활용** — 5 에포크 미세 튜닝 후 새 메시지를 분류하고 모델을 저장한다

## 진행 순서

1. **데이터셋 준비** — 6.2절 · SMS Spam Collection 다운로드, 균형 맞추기, 분할
2. **데이터 로더 만들기** — 6.3절 · 패딩으로 길이 통일, SpamDataset
3. **모델 준비: 가중치 로드와 분류 헤드** — 6.4 ~ 6.5절 · 사전 훈련 모델 확인, 출력층 교체, 층 동결
4. **분류 손실과 정확도** — 6.6절 · argmax 예측, calc_accuracy_loader, 분류용 calc_loss_batch
5. **미세 튜닝과 평가** — 6.7절 · train_classifier_simple, 손실·정확도 곡선
6. **LLM 스팸 분류기 사용하기** — 6.8절 · 새 메시지 분류, 모델 저장과 로드

## 실행 방법

슬라이드의 **실습 준비** 장표대로 작업 폴더를 만든 뒤, 노트북에 셀을 하나씩 옮겨 실행하는 것이 기본입니다. 한 번에 확인하려면:

```bash
source ~/llm/.venv/bin/activate
cd ~/llm/my-labs/ch06          # 실습 준비 슬라이드에서 만든 폴더
python ~/llm/llm-from-scratch-workbook/Chapter06/workbook/ch06_slides.py
```

## 개인 실습

| 번호 | 실습 | 제출물 |
|---|---|---|
| 6-1 | 데이터 탐색 (EDA) | EDA 노트북 + 발견한 특징 3가지 |
| 6-3 | 무엇을 얼마나 학습시킬까: 동결 전략 비교 | 결과 표 + 그래프 + 해석 |
| 6-4 | 오분류 분석과 임계값 조정 | 분석 보고서 (1쪽) |
| 6-5 | 나만의 스팸 판별 CLI 만들기 | `classify.py` + 결과 표 |

## 자주 발생하는 문제

| 증상 | 원인 | 해결 |
|---|---|---|
| `LLVM ERROR: inconsistency in registered CommandLine options` (훈련 중 커널 종료) | 최신 TensorFlow와 PyTorch가 한 프로세스에서 LLVM 충돌 | `gpt_download` (텐서플로) import **전에** `import torch._dynamo` 실행 — 슬라이드 코드에 반영됨 |
| `HTTPError` (UCI 다운로드) | 원본 서버 접속 실패 | 노트북의 백업 URL 사용(자동), 수동 다운로드 |
| `AssertionError: 데이터셋 길이 ... 초과` | max_length > context_length | `max_length=1024` 로 자르기 |
| `Error(s) in loading state_dict ... size mismatch for out_head` | 헤드 교체 전 모델에 로드 | `model.out_head = nn.Linear(768, 2)` 후 로드 |
| 정확도가 50% 근처에서 안 오름 | 동결 해제 누락 또는 lr 너무 작음 | `requires_grad` 확인, `sum(p.numel() for p in model.parameters() if p.requires_grad)` |
| `CUDA out of memory` | 전체 층 학습(설정 D) 등 | batch_size 4, 또는 동결 범위 확대 |
| 같은 문장인데 예측이 달라짐 | 패딩 길이 불일치 | `max_length=train_dataset.max_length` 유지 |

## 정리

- SMS 데이터: 언더샘플링으로 균형, 70/10/20 분할
- 패딩(50256)으로 길이 120에 맞춘 SpamDataset
- 출력층 768→2 교체, 마지막 블록·최종 정규화·헤드만 학습
- 마지막 토큰 로짓으로 손실·정확도 계산
- 5 에포크 미세 튜닝 → 테스트 정확도 약 95.7%
- 정밀도·재현율·임계값까지 고려해야 실전 분류기

**다음:** 7장에서는 출력층을 그대로 두고, 지시-응답 데이터로 GPT-2 medium을 미세 튜닝해 사람의 지시를 따르는 모델을 만듭니다.
