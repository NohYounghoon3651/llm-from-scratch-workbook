# 부록 E LoRA를 사용한 파라미터 효율적인 미세 튜닝 — 학습 가이드

> 사전 훈련 가중치는 얼리고 작은 저랭크 행렬만 학습하는 LoRA를 직접 구현해 6장 스팸 분류기를 다시 미세 튜닝합니다

교재: 부록 E (E.1~E.4) · 노트북: 080421/appendix-E/01_main-chapter-code/appendix-E.ipynb · 소요: 3시간 · 선수: 6장

## 자료

| 자료 | 위치 |
|---|---|
| 슬라이드 (학생용) | [slides/AppendixE-slides.pptx](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/blob/main/AppendixE/slides/AppendixE-slides.pptx) · [PDF](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/blob/main/AppendixE/slides/AppendixE-slides.pdf) |
| 슬라이드 코드 스크립트 | [workbook/appE_slides.py](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/blob/main/AppendixE/workbook/appE_slides.py) |
| 워크시트 | [../workbook/appE-워크시트.md](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/blob/main/workbook/appE-워크시트.md) |
| 원본 예제 코드 (길벗) | [01_main-chapter-code](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/blob/main/AppendixE/01_main-chapter-code) |

## 학습 목표

1. **LoRA 원리** — 가중치 변화 ΔW를 두 작은 행렬 **A·B의 곱**으로 근사하는 아이디어를 설명한다
2. **직접 구현** — `LoRALayer`, `LinearWithLoRA`, `replace_linear_with_lora` 를 구현한다
3. **적용과 비교** — GPT-2의 모든 Linear 층에 LoRA를 적용해 학습 파라미터를 **약 2%** 로 줄인다
4. **실전 감각** — rank·alpha의 영향, 가중치 병합, 실무 PEFT 라이브러리와의 관계를 이해한다

## 진행 순서

1. **LoRA 소개** — E.1절 · 저랭크 적응(Low-Rank Adaptation)의 아이디어
2. **데이터셋과 모델 준비** — E.2 ~ E.3절 · 6장과 동일한 스팸 데이터와 GPT-2 124M
3. **LoRA 구현과 미세 튜닝** — E.4절 · LoRALayer, LinearWithLoRA, 층 교체, 훈련

## 실행 방법

슬라이드의 **실습 준비** 장표대로 작업 폴더를 만든 뒤, 노트북에 셀을 하나씩 옮겨 실행하는 것이 기본입니다. 한 번에 확인하려면:

```bash
source ~/llm/.venv/bin/activate
cd ~/llm/my-labs/appE          # 실습 준비 슬라이드에서 만든 폴더
python ~/llm/llm-from-scratch-workbook/AppendixE/workbook/appE_slides.py
```

## 개인 실습

| 번호 | 실습 | 제출물 |
|---|---|---|
| E-1 | LoRA 가중치 병합(merge) 구현 | merge 코드 + 비교 표 |
| E-2 | rank와 alpha 하이퍼파라미터 탐색 | 결과 표 + 그래프 + 권장 설정 |
| E-3 | 적용 위치 비교: 어디에 LoRA를 붙일까 | 비교 보고서 |

## 자주 발생하는 문제

| 증상 | 원인 | 해결 |
|---|---|---|
| 학습 파라미터가 0 | LoRA 추가 **전에** 동결을 안 했거나, 추가 **후에** 전체 동결 | 순서: 전체 동결 → replace_linear_with_lora |
| `RecursionError` / 이미 감싼 층을 또 감쌈 | replace 함수를 두 번 호출 | 모델을 새로 로드 후 한 번만 호출 |
| 정확도가 오르지 않음 | B 초기화를 0이 아닌 값으로 바꿈, lr 너무 작음 | B=0 유지, lr 5e-5~1e-4 |
| `load_state_dict` 키 불일치 | LoRA 적용 전/후 구조 차이 (`linear.` 접두사) | 같은 구조(LoRA 적용 후)를 만든 뒤 로드 |
| LoRA 적용 후 추론이 느림 | 모든 층에 추가 행렬 곱 | 실습 E-1 병합 후 배포 |

## 정리

- LoRA: ΔW ≈ A·B (저랭크), 원래 W는 동결
- LoRALayer(A: in×r, B: r×out, B=0 초기화) + LinearWithLoRA
- replace_linear_with_lora로 모든 Linear를 재귀적으로 교체
- 학습 파라미터 124M → 2.67M (약 2%)
- 스팸 분류 테스트 정확도 약 97.3% (6장 95.7%)
- 병합(merge)으로 추론 오버헤드 제거, 어댑터만 배포 가능

**다음:** 학기 프로젝트: 7장 지시 미세 튜닝에 LoRA를 적용해 Colab 무료 GPU에서 355M 모델을 튜닝해 보세요.
