# 4장 밑바닥부터 GPT 모델 구현하기 — 학습 가이드

> 층 정규화, GELU 피드포워드, 숏컷 연결, 트랜스포머 블록을 조립해 1억 2,400만 파라미터 GPT-2를 완성하고 텍스트를 생성합니다

교재: 4장 (4.1~4.7) · 노트북: 080421/ch04/01_main-chapter-code/ch04.ipynb · 소요: 6시간 (3회차)

## 자료

| 자료 | 위치 |
|---|---|
| 슬라이드 (학생용) | [slides/Chapter04-slides.pptx](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/blob/main/Chapter04/slides/Chapter04-slides.pptx) · [PDF](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/blob/main/Chapter04/slides/Chapter04-slides.pdf) |
| 슬라이드 코드 스크립트 | [workbook/ch04_slides.py](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/blob/main/Chapter04/workbook/ch04_slides.py) |
| 워크시트 | [../workbook/ch04-워크시트.md](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/blob/main/workbook/ch04-워크시트.md) |
| 원본 예제 코드 (길벗) | [01_main-chapter-code](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/blob/main/Chapter04/01_main-chapter-code) |

## 학습 목표

1. **GPT 전체 구조** — 임베딩 → 트랜스포머 블록 ×N → 최종 정규화 → 출력층의 흐름을 그리고 설명한다
2. **구성 요소 구현** — `LayerNorm`, `GELU`, `FeedForward`, 숏컷 연결을 직접 구현하고 역할을 설명한다
3. **모델 조립** — `TransformerBlock` 과 `GPTModel` 을 완성하고 파라미터 수·메모리를 계산한다
4. **텍스트 생성** — 탐욕적 디코딩 `generate_text_simple` 로 토큰을 하나씩 생성한다

## 진행 순서

1. **구조 구현하기: 설정과 더미 모델** — 4.1절 · GPT_CONFIG_124M, DummyGPTModel 로 데이터 흐름 확인
2. **층 정규화** — 4.2절 · 활성화 값을 평균 0, 분산 1로 맞춰 학습 안정화
3. **GELU와 피드포워드 네트워크** — 4.3절 · 부드러운 활성화 함수와 4배 확장 MLP
4. **숏컷 연결** — 4.4절 · 잔차 연결로 그레이디언트 소실 막기
5. **트랜스포머 블록과 GPT 모델** — 4.5 ~ 4.6절 · 모든 부품을 조립하고 파라미터 수 계산
6. **텍스트 생성** — 4.7절 · 로짓 → 확률 → 다음 토큰, 반복으로 문장 만들기

## 실행 방법

슬라이드의 **실습 준비** 장표대로 작업 폴더를 만든 뒤, 노트북에 셀을 하나씩 옮겨 실행하는 것이 기본입니다. 한 번에 확인하려면:

```bash
source ~/llm/.venv/bin/activate
cd ~/llm/my-labs/ch04          # 실습 준비 슬라이드에서 만든 폴더
python ~/llm/llm-from-scratch-workbook/Chapter04/workbook/ch04_slides.py
```

## 개인 실습

| 번호 | 실습 | 제출물 |
|---|---|---|
| 4-1 | 직접 만든 LayerNorm vs nn.LayerNorm | `lab4-1.ipynb` + 표 |
| 4-2 | GELU vs ReLU 그레이디언트 비교 | 그래프 이미지 + 표 |
| 4-3 | 깊이를 늘리면 소실은 얼마나 심해질까 | 그래프 + 해석 5줄 |
| 4-5 | 모델 해부: 구성 요소별 파라미터 지도 | 표 + 원그래프 + 파일 크기 비교 |
| 4-6 | 생성 과정 들여다보기: 후보 토큰 출력 | `my_gen.py` + 실행 결과 캡처 |

## 자주 발생하는 문제

| 증상 | 원인 | 해결 |
|---|---|---|
| `ModuleNotFoundError: previous_chapters` | 같은 폴더에 파일이 없음 | 저장소의 `ch04/.../previous_chapters.py` 를 노트북 폴더로 복사 |
| `IndexError: index out of range` (pos_emb) | 입력 길이 > context_length | `idx[:, -context_size:]` 로 자르기 |
| `RuntimeError: Tensors must have same number of dimensions` (cat) | idx_next 가 1차원 | `argmax(..., keepdim=True)` |
| CPU 메모리 부족 / 커널 종료 | GPT 모델 여러 개를 동시에 생성 | `del model; gc.collect()`, 커널 재시작 |
| 생성 결과가 매번 다름 | `model.eval()` 미호출 (드롭아웃) | 생성 전 `model.eval()` |
| 파라미터 수가 124M이 아님 | 출력층을 별도로 두었기 때문 (정상) | 가중치 묶기 개념 참고 |

## 정리

- GPT = 임베딩 → 트랜스포머 블록 ×12 → 최종 LayerNorm → 출력층
- LayerNorm: 토큰 벡터별 평균 0, 분산 1 + 학습 가능한 scale/shift
- FeedForward: 768→3072→768, GELU 활성화
- 숏컷 연결로 깊은 네트워크의 그레이디언트 소실 방지
- GPTModel 파라미터 163M (가중치 묶기 시 124M), float32 약 622MB
- generate_text_simple: 마지막 로짓 → argmax → 이어 붙이기 반복

**다음:** 5장에서는 손실 함수와 혼잡도로 생성 품질을 측정하고, 훈련 루프로 모델을 직접 학습시킨 뒤, OpenAI의 GPT-2 가중치를 불러옵니다.
