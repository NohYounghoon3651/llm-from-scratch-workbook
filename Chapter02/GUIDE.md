# 2장 텍스트 데이터 다루기 — 학습 가이드

> 텍스트 → 토큰 → 토큰 ID → 입력-타깃 쌍 → 임베딩 벡터로 이어지는 데이터 파이프라인을 직접 구현합니다

교재: 2장 (2.1~2.8) · 노트북: 080421/ch02/01_main-chapter-code/ch02.ipynb · 소요: 4시간 (2회차)

## 자료

| 자료 | 위치 |
|---|---|
| 슬라이드 (학생용) | [slides/Chapter02-slides.pptx](slides/Chapter02-slides.pptx) · [PDF](slides/Chapter02-slides.pdf) |
| 슬라이드 코드 스크립트 | [workbook/ch02_slides.py](workbook/ch02_slides.py) |
| 워크시트 | [../workbook/ch02-워크시트.md](../workbook/ch02-워크시트.md) |
| 원본 예제 코드 (길벗) | [01_main-chapter-code](01_main-chapter-code) |

## 학습 목표

1. **토크나이저 구현** — 정규식으로 텍스트를 쪼개고 어휘사전으로 **인코드/디코드**하는 클래스를 만든다
2. **BPE 이해** — GPT-2의 **바이트 페어 인코딩**이 모르는 단어를 처리하는 방식을 설명한다
3. **데이터 로더** — 슬라이딩 윈도로 **입력-타깃 쌍**을 만드는 `Dataset`·`DataLoader`를 구현한다
4. **임베딩** — 토큰 임베딩 + 위치 임베딩으로 LLM 입력 텐서 `(batch, tokens, dim)`을 만든다

## 진행 순서

1. **단어 임베딩과 토큰화** — 2.1 ~ 2.2절 · 왜 숫자로 바꿔야 하는가, 정규식으로 토큰 나누기
2. **토큰 ID와 특수 토큰** — 2.3 ~ 2.4절 · 어휘사전, SimpleTokenizerV1/V2, <|unk|> 와 <|endoftext|>
3. **바이트 페어 인코딩 (BPE)** — 2.5절 · GPT-2가 사용하는 tiktoken 토크나이저
4. **슬라이딩 윈도로 데이터 샘플링** — 2.6절 · 다음 토큰 예측을 위한 입력-타깃 쌍과 PyTorch DataLoader
5. **토큰 임베딩과 위치 임베딩** — 2.7 ~ 2.8절 · nn.Embedding, 위치 정보 추가, 최종 입력 텐서

## 실행 방법

슬라이드의 **실습 준비** 장표대로 작업 폴더를 만든 뒤, 노트북에 셀을 하나씩 옮겨 실행하는 것이 기본입니다. 한 번에 확인하려면:

```bash
source ~/llm/.venv/bin/activate
cd ~/llm/my-labs/ch02          # 실습 준비 슬라이드에서 만든 폴더
python ~/llm/llm-from-scratch-workbook/Chapter02/workbook/ch02_slides.py
```

## 개인 실습

| 번호 | 실습 | 제출물 |
|---|---|---|
| 2-1 | 나만의 텍스트로 어휘사전 만들기 | `lab2-1.ipynb` (결과 표 포함) |
| 2-2 | BPE 탐험: 단어가 어떻게 쪼개질까 | 결과 표 + 관찰한 패턴 3가지 |
| 2-3 | stride와 batch_size 실험 | 예측·실측 비교표 |
| 2-5 | 임베딩 = 원-핫 × 행렬 증명 | `lab2-5.ipynb` |
| 2-6 | 종합: 나만의 데이터 파이프라인 | `my_data.py` + 실행 노트북 |

## 자주 발생하는 문제

| 증상 | 원인 | 해결 |
|---|---|---|
| `KeyError: 'Hello'` | V1 토크나이저 어휘사전에 없는 단어 | V2 사용 또는 tiktoken 사용 |
| `ValueError: Encountered text corresponding to disallowed special token` | `</endoftext/>` 가 텍스트에 포함 | `encode(text, allowed_special={"</endoftext/>"})` |
| `AssertionError: 토큰화된 입력의 개수는...` | 텍스트가 max_length보다 짧음 | max_length를 줄이거나 텍스트를 늘림 |
| `IndexError: index out of range in self` | 위치 ID가 context_length 이상 | 입력 길이 ≤ context_length 확인 |
| `RuntimeError: ... DataLoader worker` | Windows/노트북에서 num_workers>0 | `num_workers=0` |
| tiktoken 첫 실행이 느리거나 실패 | BPE 파일 다운로드 필요 (네트워크) | 인터넷 연결 확인, 한 번 받으면 캐시됨 |

## 정리

- 텍스트 → 토큰 → ID: 정규식 토크나이저와 어휘사전으로 직접 구현
- 특수 토큰 `<|unk|>`, `<|endoftext|>` 로 미지어·문서 경계 표현
- GPT-2 BPE(tiktoken)는 모르는 단어를 하위 단어로 분해 (어휘 50,257)
- 슬라이딩 윈도: 타깃 = 입력을 한 칸 이동, stride로 겹침 조절
- `nn.Embedding` 은 ID로 행을 꺼내는 학습 가능한 룩업 테이블
- 최종 입력 = 토큰 임베딩 + 위치 임베딩 → `(batch, tokens, dim)`

**다음:** 3장에서는 이 입력 임베딩을 받아 '어떤 토큰에 주목할지' 계산하는 셀프 어텐션을 단계별로 구현합니다.
