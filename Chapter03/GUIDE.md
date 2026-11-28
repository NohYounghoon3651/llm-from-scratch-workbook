# 3장 어텐션 메커니즘 구현하기 — 학습 가이드

> 가중치 없는 셀프 어텐션에서 시작해 코잘 마스크와 멀티 헤드 어텐션까지, GPT의 심장을 한 단계씩 조립합니다

교재: 3장 (3.1~3.6) · 노트북: 080421/ch03/01_main-chapter-code/ch03.ipynb · 소요: 6시간 (3회차)

## 자료

| 자료 | 위치 |
|---|---|
| 슬라이드 (학생용) | [slides/Chapter03-slides.pptx](slides/Chapter03-slides.pptx) · [PDF](slides/Chapter03-slides.pdf) |
| 슬라이드 코드 스크립트 | [workbook/ch03_slides.py](workbook/ch03_slides.py) |
| 워크시트 | [../workbook/ch03-워크시트.md](../workbook/ch03-워크시트.md) |
| 원본 예제 코드 (길벗) | [01_main-chapter-code](01_main-chapter-code) |

## 학습 목표

1. **어텐션 직관** — RNN 인코더-디코더의 한계와 어텐션이 그것을 해결하는 방식을 설명한다
2. **셀프 어텐션 계산** — 점곱 → 소프트맥스 → 가중합 3단계로 **문맥 벡터**를 손과 코드로 계산한다
3. **Q·K·V와 스케일링** — 학습 가능한 가중치 행렬로 쿼리·키·값을 만들고 √d_k 로 나누는 이유를 안다
4. **코잘 + 멀티 헤드** — 미래 토큰을 가리는 마스크, 드롭아웃, 여러 헤드를 병렬 계산하는 `MultiHeadAttention` 을 구현한다

## 진행 순서

1. **왜 어텐션인가** — 3.1 ~ 3.2절 · 긴 시퀀스 모델링의 문제와 어텐션의 등장
2. **가중치 없는 단순 셀프 어텐션** — 3.3절 · 점곱, 소프트맥스, 가중합 3단계를 손으로 따라가기
3. **학습 가능한 가중치를 가진 셀프 어텐션** — 3.4절 · 쿼리·키·값 행렬과 스케일드 점곱 어텐션
4. **코잘 어텐션** — 3.5절 · 미래 토큰 가리기, 드롭아웃, CausalAttention 클래스
5. **멀티 헤드 어텐션** — 3.6절 · 헤드 쌓기와 가중치 분할로 효율적으로 구현하기

## 실행 방법

슬라이드의 **실습 준비** 장표대로 작업 폴더를 만든 뒤, 노트북에 셀을 하나씩 옮겨 실행하는 것이 기본입니다. 한 번에 확인하려면:

```bash
source ~/llm/.venv/bin/activate
cd ~/llm/my-labs/ch03          # 실습 준비 슬라이드에서 만든 폴더
python ~/llm/llm-from-scratch-workbook/Chapter03/workbook/ch03_slides.py
```

## 개인 실습

| 번호 | 실습 | 제출물 |
|---|---|---|
| 3-1 | 손으로 계산하는 어텐션 | 손 계산 사진 또는 표 + 검증 코드 |
| 3-2 | 스케일링 실험: √d_k 가 없으면? | 표 + 그래프 이미지 |
| 3-3 | 코잘 마스크가 정말 미래를 막는지 검증 | 실험 코드 + 결과 해석 3줄 |
| 3-5 | GPT-2 규모 멀티 헤드 어텐션 분석 | 파라미터 비교 + 시간 측정 표 |
| 3-6 | 어텐션 가중치 히트맵 시각화 | 히트맵 이미지 + 관찰 메모 |

## 자주 발생하는 문제

| 증상 | 원인 | 해결 |
|---|---|---|
| `RuntimeError: mat1 and mat2 shapes cannot be multiplied` | 행렬 곱 차원 불일치 | 각 단계에서 `.shape` 출력, 전치 축 확인 |
| `RuntimeError: view size is not compatible...` | transpose 후 비연속 메모리에 view | `.contiguous().view(...)` 또는 `.reshape(...)` |
| `AssertionError: d_out은 num_heads로...` | d_out % num_heads != 0 | 예: 768/12, 64/4 처럼 나누어떨어지게 |
| softmax 결과에 `nan` | 한 행 전체가 `-inf` 로 마스킹됨 | 마스크 방향(`triu`, `diagonal=1`) 확인 |
| 실행할 때마다 결과가 다름 | 드롭아웃 활성 또는 시드 미설정 | `torch.manual_seed`, `model.eval()`, dropout=0.0 |
| `keys.T` 경고/오류 (3차원) | 배치 텐서에 `.T` 사용 | `keys.transpose(1, 2)` 사용 |

## 정리

- 셀프 어텐션 = 점곱 → 소프트맥스 → 가중합으로 문맥 벡터 계산
- 학습 가능한 W_q, W_k, W_v 로 쿼리·키·값 투영
- 스케일드 점곱: 점수를 `√d_k` 로 나눠 안정적 학습
- 코잘 마스크: 미래 위치 점수를 `-inf` 로 → 다음 토큰 예측 가능
- 드롭아웃: 훈련 중 어텐션 가중치 일부를 무작위로 제거
- 멀티 헤드: view/transpose로 헤드를 나눠 병렬 계산 + out_proj

**다음:** 4장에서는 MultiHeadAttention에 층 정규화, GELU 피드포워드, 숏컷 연결을 더해 트랜스포머 블록을 만들고 12층 GPT 모델을 완성합니다.
