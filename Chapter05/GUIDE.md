# 5장 레이블이 없는 데이터를 활용한 사전 훈련 — 학습 가이드

> 손실 함수로 생성 품질을 측정하고, 훈련 루프로 GPT를 직접 학습시킨 뒤, 디코딩 전략과 OpenAI GPT-2 가중치 로드까지 실습합니다

교재: 5장 (5.1~5.5) · 노트북: 080421/ch05/01_main-chapter-code/ch05.ipynb · 소요: 8시간 (4회차) · GPU 권장(필수 아님)

## 자료

| 자료 | 위치 |
|---|---|
| 슬라이드 (학생용) | [slides/Chapter05-slides.pptx](slides/Chapter05-slides.pptx) · [PDF](slides/Chapter05-slides.pdf) |
| 슬라이드 코드 스크립트 | [workbook/ch05_slides.py](workbook/ch05_slides.py) |
| 워크시트 | [../workbook/ch05-워크시트.md](../workbook/ch05-워크시트.md) |
| 원본 예제 코드 (길벗) | [01_main-chapter-code](01_main-chapter-code) |

## 학습 목표

1. **손실과 혼잡도** — 생성 결과를 **크로스 엔트로피 손실**과 **혼잡도(perplexity)** 로 수치화한다
2. **훈련 루프** — `train_model_simple` 로 GPT를 학습시키고 훈련·검증 손실 곡선을 해석한다
3. **디코딩 전략** — **온도 스케일링**과 **top-k 샘플링**으로 생성의 다양성을 제어한다
4. **가중치 저장·로드** — `state_dict` 저장/로드와 OpenAI GPT-2 124M 가중치를 우리 모델에 이식한다

## 진행 순서

1. **텍스트 생성 모델 평가** — 5.1절 · 크로스 엔트로피 손실과 혼잡도
2. **LLM 훈련하기** — 5.2절 · train_model_simple, 손실 곡선, 과대적합
3. **무작위성을 제어하는 디코딩 전략** — 5.3절 · 온도 스케일링, top-k 샘플링, 개선된 generate 함수
4. **모델 저장과 로드** — 5.4절 · state_dict, 옵티마이저 상태를 포함한 체크포인트
5. **OpenAI GPT-2 가중치 로드** — 5.5절 · 공개 체크포인트를 우리 GPTModel 에 이식하기

## 실행 방법

슬라이드의 **실습 준비** 장표대로 작업 폴더를 만든 뒤, 노트북에 셀을 하나씩 옮겨 실행하는 것이 기본입니다. 한 번에 확인하려면:

```bash
source ~/llm/.venv/bin/activate
cd ~/llm/my-labs/ch05          # 실습 준비 슬라이드에서 만든 폴더
python ~/llm/llm-from-scratch-workbook/Chapter05/workbook/ch05_slides.py
```

## 개인 실습

| 번호 | 실습 | 제출물 |
|---|---|---|
| 5-1 | 크로스 엔트로피 손계산 검증 | 계산표 + 코드 |
| 5-2 | 나의 첫 GPT 훈련과 시간 측정 | 그래프 + 시간·손실 표 + 생성 문장 3개 |
| 5-3 | 조기 종료와 최적 체크포인트 저장 | 개선된 함수 코드 + 실행 로그 |
| 5-5 | 디코딩 전략 비교 실험 | 결과 표 + 히트맵 + 선택 근거 |
| 5-6 | GPT-2로 만드는 '문장 자연스러움 측정기' | 함수 코드 + 9문장 × 2모델 결과 표 |

## 자주 발생하는 문제

| 증상 | 원인 | 해결 |
|---|---|---|
| `ModuleNotFoundError: No module named 'tensorflow'` | 텐서플로 미설치 | `uv pip install tensorflow` |
| `LLVM ERROR: inconsistency in registered CommandLine options` (훈련 중 커널 종료) | 최신 TensorFlow와 PyTorch가 한 프로세스에서 LLVM 충돌 | `gpt_download` (텐서플로) import **전에** `import torch._dynamo` 실행 — 슬라이드 코드에 반영됨 |
| 다운로드 중 `HTTPError` / `URLError` | OpenAI 원본 URL 접속 실패 | 재실행, `gpt_download.py` 의 백업 URL 사용 |
| `ValueError: 크기가 다릅니다` | context_length·qkv_bias 설정 불일치 | `context_length=1024`, `qkv_bias=True` |
| `CUDA out of memory` | GPU 메모리 부족 | batch_size↓, 이전 모델 `del` + `torch.cuda.empty_cache()` |
| CPU 훈련이 너무 느림 | 1억 6천만 파라미터 모델 | Colab T4 사용, 또는 n_layers·emb_dim 축소 실험 |
| `RuntimeError: Expected all tensors on the same device` | 입력은 CPU, 모델은 GPU | `text_to_token_ids(...).to(device)` |
| 손실이 `nan` | 학습률 과대 또는 데이터 오류 | lr 낮추기, 부록 D 그레이디언트 클리핑 |

## 정리

- 크로스 엔트로피 = 정답 토큰 음의 평균 로그 확률, 혼잡도 = exp(손실)
- 훈련 루프: zero_grad → loss → backward → step, 주기적 평가
- 작은 데이터 + 큰 모델 → 과대적합 (훈련↓, 검증 정체)
- 온도: 분포의 뾰족함 조절 / top-k: 상위 k개만 후보
- state_dict 저장·로드, 재개 시 옵티마이저 상태도 저장
- OpenAI GPT-2 가중치 → 이름 매핑 + 전치 + 가중치 묶기

**다음:** 6장에서는 사전 훈련된 GPT-2에 분류 헤드를 붙여 SMS 스팸 분류기로 미세 튜닝합니다.
