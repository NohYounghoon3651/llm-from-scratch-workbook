# 부록 D 훈련 루프에 부가 기능 추가하기 — 학습 가이드

> 학습률 웜업, 코사인 감쇠, 그레이디언트 클리핑으로 5장의 훈련 루프를 실전 LLM 훈련에 가깝게 개선합니다

교재: 부록 D (D.1~D.4) · 노트북: 080421/appendix-D/01_main-chapter-code/appendix-D.ipynb · 소요: 3시간 · 선수: 5장

## 자료

| 자료 | 위치 |
|---|---|
| 슬라이드 (학생용) | [slides/AppendixD-slides.pptx](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/blob/main/AppendixD/slides/AppendixD-slides.pptx) · [PDF](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/blob/main/AppendixD/slides/AppendixD-slides.pdf) |
| 슬라이드 코드 스크립트 | [workbook/appD_slides.py](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/blob/main/AppendixD/workbook/appD_slides.py) |
| 워크시트 | [../workbook/appD-워크시트.md](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/blob/main/workbook/appD-워크시트.md) |
| 원본 예제 코드 (길벗) | [01_main-chapter-code](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/blob/main/AppendixD/01_main-chapter-code) |

## 학습 목표

1. **학습률 웜업** — 초기 몇 스텝 동안 학습률을 선형으로 올리는 이유와 구현을 이해한다
2. **코사인 감쇠** — 웜업 이후 학습률을 코사인 곡선으로 줄여 안정적으로 수렴시킨다
3. **그레이디언트 클리핑** — 그레이디언트 노름을 1.0 이하로 제한해 폭주를 막는다
4. **통합** — 세 기법을 합친 `train_model` 함수로 GPT를 훈련하고 5장 결과와 비교한다

## 진행 순서

1. **학습률 웜업과 코사인 감쇠** — D.1 ~ D.2절 · 스텝마다 학습률을 직접 계산해 옵티마이저에 적용
2. **그레이디언트 클리핑** — D.3절 · 그레이디언트 노름을 제한해 폭주 방지
3. **수정된 훈련 함수** — D.4절 · 웜업 + 코사인 감쇠 + 클리핑을 통합한 train_model

## 실행 방법

슬라이드의 **실습 준비** 장표대로 작업 폴더를 만든 뒤, 노트북에 셀을 하나씩 옮겨 실행하는 것이 기본입니다. 한 번에 확인하려면:

```bash
source ~/llm/.venv/bin/activate
cd ~/llm/my-labs/appD          # 실습 준비 슬라이드에서 만든 폴더
python ~/llm/llm-from-scratch-workbook/AppendixD/workbook/appD_slides.py
```

## 개인 실습

| 번호 | 실습 | 제출물 |
|---|---|---|
| D-1 | 스케줄 함수로 분리하고 PyTorch 스케줄러와 비교 | 함수 코드 + 그래프 2장 |
| D-2 | 5장 vs 부록 D 훈련 비교 실험 | 그래프 + 표 + 결론 |
| D-3 | 그레이디언트 노름 모니터링 대시보드 | 수정 코드 + 그래프 |

## 자주 발생하는 문제

| 증상 | 원인 | 해결 |
|---|---|---|
| `ZeroDivisionError` (lr_increment) | warmup_steps = 0 (데이터·에포크가 너무 적음) | `max(1, int(0.2 * total_steps))` |
| 학습률 그래프가 직선 | `param_group["lr"]` 갱신 누락 | 모든 param_group에 lr 대입 확인 |
| peak_lr 이 의도와 다름 | 옵티마이저 생성 시 lr 미지정 (기본 1e-3) | `AdamW(..., lr=peak_lr)` 명시 |
| 손실이 `nan` | 학습률 과대, 클리핑 누락 | peak_lr↓, 클리핑 위치(backward 뒤) 확인 |
| 책과 저장소 코드가 다름 | 출판 후 정오표 반영 | 저장소 코드 주석(ORIG_BOOK_VERSION 등) 참고 |

## 정리

- 웜업: initial_lr → peak_lr 선형 증가로 초기 불안정 방지
- 코사인 감쇠: peak_lr → min_lr 부드럽게 감소
- 학습률은 `optimizer.param_groups[i]["lr"]` 로 매 스텝 직접 설정
- clip_grad_norm_: 전체 그레이디언트 노름을 max_norm 이하로 (방향 유지)
- train_model = train_model_simple + 스케줄 + 클리핑
- 작은 데이터의 과대적합은 데이터로 해결해야 함

**다음:** 부록 E에서는 전체 가중치 대신 저랭크 행렬만 학습하는 LoRA로 6장 스팸 분류기를 효율적으로 미세 튜닝합니다.
