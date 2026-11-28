# 7장 지시를 따르도록 미세 튜닝하기 — 학습 가이드

> 지시-응답 데이터 1,100개로 GPT-2 medium(355M)을 지도 미세 튜닝하고, 응답을 추출해 Llama 3로 자동 채점합니다

교재: 7장 (7.1~7.9) · 노트북: 080421/ch07/01_main-chapter-code/ch07.ipynb · 소요: 8시간 (4회차) · GPU 강력 권장 (Colab T4)

## 자료

| 자료 | 위치 |
|---|---|
| 슬라이드 (학생용) | [slides/Chapter07-slides.pptx](slides/Chapter07-slides.pptx) · [PDF](slides/Chapter07-slides.pdf) |
| 슬라이드 코드 스크립트 | [workbook/ch07_slides.py](workbook/ch07_slides.py) |
| 워크시트 | [../workbook/ch07-워크시트.md](../workbook/ch07-워크시트.md) |
| 원본 예제 코드 (길벗) | [01_main-chapter-code](01_main-chapter-code) |

## 학습 목표

1. **지시 데이터와 포맷** — instruction·input·output 데이터를 **Alpaca 스타일 프롬프트**로 변환한다
2. **효율적 배치 구성** — 배치별 패딩, 타깃 이동, `-100` 마스킹을 하는 **커스텀 collate 함수**를 구현한다
3. **지도 미세 튜닝 (SFT)** — GPT-2 355M을 2 에포크 미세 튜닝하고 응답을 추출·저장한다
4. **LLM으로 평가** — Ollama + Llama 3를 심사관으로 써서 0~100점 자동 채점을 한다

## 진행 순서

1. **지시 데이터셋 준비** — 7.1 ~ 7.2절 · 지시 미세 튜닝의 개념, 데이터 형식, 프롬프트 스타일
2. **훈련 배치 만들기** — 7.3 ~ 7.4절 · InstructionDataset, 커스텀 collate 함수, -100 마스킹
3. **사전 훈련된 LLM 로드와 미세 튜닝** — 7.5 ~ 7.6절 · GPT-2 medium 355M, 2 에포크 SFT
4. **응답 추출과 저장** — 7.7절 · 테스트 세트 응답 생성, JSON 저장, 모델 저장
5. **LLM으로 평가하기** — 7.8절 · Ollama 설치, Llama 3 심사관, 평균 점수

## 실행 방법

슬라이드의 **실습 준비** 장표대로 작업 폴더를 만든 뒤, 노트북에 셀을 하나씩 옮겨 실행하는 것이 기본입니다. 한 번에 확인하려면:

```bash
source ~/llm/.venv/bin/activate
cd ~/llm/my-labs/ch07          # 실습 준비 슬라이드에서 만든 폴더
python ~/llm/llm-from-scratch-workbook/Chapter07/workbook/ch07_slides.py
```

## 개인 실습

| 번호 | 실습 | 제출물 |
|---|---|---|
| 7-1 | 나만의 지시 데이터 만들기 | `my-instructions.json` + 분석 노트북 |
| 7-3 | 모델 크기와 데이터 양의 효과 | 비교 보고서 |
| 7-4 | 사람이 먼저 채점하기 (평가 기준표) | 루브릭 + 점수 JSON + 분석 |
| 7-5 | LLM 심사관 신뢰도 검증 | 평가 노트북 + 결론 5줄 |
| 7-6 | 나만의 미니 챗봇 CLI | `chat.py` + 대화 캡처 |

## 자주 발생하는 문제

| 증상 | 원인 | 해결 |
|---|---|---|
| `LLVM ERROR: inconsistency in registered CommandLine options` (훈련 중 커널 종료) | 최신 TensorFlow와 PyTorch가 한 프로세스에서 LLVM 충돌 | `gpt_download` (텐서플로) import **전에** `import torch._dynamo` 실행 — 슬라이드 코드에 반영됨 |
| `CUDA out of memory` (355M 훈련) | 가중치+그레이디언트+AdamW 상태 | batch_size 4/2, 124M 사용, 부록 E LoRA |
| `RuntimeError: Ollama가 실행 중이 아닙니다` | ollama serve 미실행 | 별도 터미널에서 `ollama serve`, `curl localhost:11434` |
| `URLError: Connection refused` (11434) | Ollama 포트 미개방 / Colab 환경 | 로컬에서 실행, 또는 사람 평가(실습 7-4)로 대체 |
| `점수로 변환할 수 없습니다: I'd rate...` | Llama 3가 숫자 외 문장 출력 | 'Respond with the integer number only' 유지, 정규식으로 숫자 추출 |
| 응답이 끝나지 않고 계속 생성 | `eos_id` 미지정 또는 훈련 부족 | `eos_id=50256`, 에포크·데이터 확인 |
| 응답에 `### Instruction:` 이 또 나옴 | 미세 튜닝 전 모델 사용 / 템플릿 불일치 | SFT 가중치 로드 확인, format_input 동일하게 |
| 355M 다운로드가 매우 느림 | 1.42GB 파일 | 수업 전 미리 다운로드, 드라이브·링크 재사용 |

## 정리

- 지시 데이터 1,100개 → Alpaca 템플릿으로 포맷, 85/5/10 분할
- 커스텀 collate: 배치별 패딩, 타깃 한 칸 이동, 패딩 -100 마스킹
- GPT-2 355M을 lr 5e-5로 2 에포크 SFT (5장 훈련 함수 재사용)
- eos_id로 생성 종료, 프롬프트 길이만큼 잘라 응답 추출
- Ollama + Llama 3로 0~100점 자동 채점 (평균 약 50점)
- 다음 단계: 선호도 튜닝(DPO), LoRA, 더 큰 공개 모델

**다음:** 부록 D에서 학습률 웜업·코사인 감쇠·그레이디언트 클리핑으로 훈련 루프를 개선하고, 부록 E에서 LoRA로 적은 자원으로 미세 튜닝합니다.
