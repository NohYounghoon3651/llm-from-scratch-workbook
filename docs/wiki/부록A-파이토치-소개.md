# 부록 A 파이토치 소개 — 학습 가이드

> 텐서, 자동 미분, nn.Module, Dataset/DataLoader, 훈련 루프, GPU와 다중 GPU 훈련까지 본문 실습에 필요한 파이토치 기초를 다집니다

교재: 부록 A (A.1~A.9) · 노트북: 080421/appendix-A/01_main-chapter-code/code-part1.ipynb, code-part2.ipynb · 소요: 4시간 · 2장 이전 또는 병행 권장

## 자료

| 자료 | 위치 |
|---|---|
| 슬라이드 (학생용) | [slides/AppendixA-slides.pptx](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/blob/main/AppendixA/slides/AppendixA-slides.pptx) · [PDF](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/blob/main/AppendixA/slides/AppendixA-slides.pdf) |
| 슬라이드 코드 스크립트 | [workbook/appA_slides.py](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/blob/main/AppendixA/workbook/appA_slides.py) |
| 워크시트 | [../workbook/appA-워크시트.md](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/blob/main/workbook/appA-워크시트.md) |
| 원본 예제 코드 (길벗) | [01_main-chapter-code](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/blob/main/AppendixA/01_main-chapter-code) |

## 학습 목표

1. **텐서 다루기** — 텐서 생성·자료형·모양 변경·행렬 곱을 자유롭게 사용한다
2. **자동 미분** — 계산 그래프와 `backward()`, `requires_grad` 의 의미를 설명한다
3. **모델과 데이터** — `nn.Module` 로 다층 신경망을, `Dataset`/`DataLoader` 로 배치 파이프라인을 만든다
4. **훈련과 GPU** — 표준 훈련 루프를 작성하고, 모델 저장·로드와 GPU 훈련을 수행한다

## 진행 순서

1. **파이토치와 텐서** — A.1 ~ A.2절 · 설치 확인, 텐서 생성, 자료형, 주요 연산
2. **계산 그래프와 자동 미분** — A.3 ~ A.4절 · 순전파 계산 그래프, grad, backward
3. **다층 신경망과 데이터 로더** — A.5 ~ A.6절 · nn.Module, 파라미터, Dataset, DataLoader
4. **훈련 루프와 모델 저장** — A.7 ~ A.8절 · 표준 훈련 루프, 정확도, state_dict
5. **GPU로 훈련 성능 최적화** — A.9절 · 장치 이동, 단일 GPU 훈련, 다중 GPU(DDP)

## 실행 방법

슬라이드의 **실습 준비** 장표대로 작업 폴더를 만든 뒤, 노트북에 셀을 하나씩 옮겨 실행하는 것이 기본입니다. 한 번에 확인하려면:

```bash
source ~/llm/.venv/bin/activate
cd ~/llm/my-labs/appA          # 실습 준비 슬라이드에서 만든 폴더
python ~/llm/llm-from-scratch-workbook/AppendixA/workbook/appA_slides.py
```

## 개인 실습

| 번호 | 실습 | 제출물 |
|---|---|---|
| A-1 | 텐서 조작 드릴 10문제 | `labA-1.ipynb` |
| A-2 | 자동 미분을 손으로 검증하기 | 계산 과정 + 코드 |
| A-3 | 2차원 분류기 훈련과 결정 경계 그리기 | 노트북 + 그림 2장 |
| A-4 | CPU vs GPU 훈련 속도 교차점 찾기 | 시간 표 + 해석 |

## 자주 발생하는 문제

| 증상 | 원인 | 해결 |
|---|---|---|
| `RuntimeError: Expected all tensors to be on the same device` | 모델/데이터 장치 불일치 | 모델·입력·레이블 모두 `.to(device)` |
| `RuntimeError: Trying to backward through the graph a second time` | 그래프를 재사용해 backward 두 번 | `retain_graph=True` 또는 순전파 다시 수행 |
| 손실이 줄지 않음 | `zero_grad` 누락으로 그레이디언트 누적 | 루프마다 `optimizer.zero_grad()` |
| `expected scalar type Long but found Float` | cross_entropy 레이블이 실수형 | 레이블을 `torch.long` 으로 |
| `AttributeError: ... has no attribute 'parameters'` | nn.Module 상속 누락 / super().__init__() 누락 | `class X(nn.Module)` + `super().__init__()` |
| DDP 실행 시 멈춤/오류 | 노트북에서 실행, 포트 충돌 | 스크립트로 `torchrun` 실행, `MASTER_PORT` 변경 |

## 정리

- 텐서: 다차원 배열 + 자료형(float32 기본) + GPU 지원
- autograd: 계산 그래프 기록 → backward()로 그레이디언트 자동 계산
- nn.Module: __init__ 에 층, forward 에 흐름, 파라미터 자동 관리
- Dataset(샘플 하나) + DataLoader(배치·셔플·병렬)
- 훈련 루프 5줄: forward → loss → zero_grad → backward → step
- GPU: 모델과 데이터를 같은 장치로, 다중 GPU는 DDP

**다음:** 이제 2장으로 돌아가 이 도구들로 LLM용 데이터 파이프라인을 만들어 봅니다.
