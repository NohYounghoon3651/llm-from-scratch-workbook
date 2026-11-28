# 1장 대규모 언어 모델 이해하기 — 슬라이드 코드 실행 스크립트 (tools/docs/gen.js 로 생성, 직접 수정 금지)
# 슬라이드와 같은 순서로 실행합니다. 장 폴더의 실습 준비 슬라이드대로 파일을 복사한 작업 폴더에서 실행하세요.
# 빈칸 채우기 슬라이드는 주석으로만 넣었습니다 (workbook/ch01-워크시트.md 참고).

# %% 실습 1-2 토큰 맛보기: 영어 vs 한국어
import tiktoken

tok = tiktoken.get_encoding("gpt2")

samples = [
    "Every effort moves you",
    "Large language models are deep neural networks.",
    "대규모 언어 모델은 심층 신경망입니다.",
]
for s in samples:
    ids = tok.encode(s)
    pieces = [tok.decode([i]) for i in ids]
    print(f"{len(s):3d}자 → {len(ids):3d}토큰 | {pieces[:8]}")
