# 원본 대비 수정 사항

슬라이드 코드를 2026년 11월 기준 최신 패키지(Python 3.12, PyTorch 2.15, TensorFlow 2.21)로 직접 실행하면서 찾은 문제와 수정 내용입니다.
원본은 `original-080421` 브랜치에 있습니다: `git diff origin/original-080421 origin/main -- Chapter05`

## 1. TensorFlow·PyTorch LLVM 충돌 (5·6·7장, 부록 E)

**증상** GPT-2 가중치를 불러온 뒤 훈련을 시작하면 `optimizer.step()` 에서 커널(프로세스)이 아무 파이썬 예외 없이 죽습니다.

```
LLVM ERROR: inconsistency in registered CommandLine options
```

**원인** `gpt_download.py` 가 TensorFlow 를 먼저 불러오면, 두 라이브러리가 각자 내장한 LLVM 이 같은 프로세스 안에서 같은 옵션을 두 번 등록합니다. PyTorch 가 옵티마이저 단계에서 `torch._dynamo` 를 처음 불러올 때 충돌이 납니다. 원본 노트북이 작성될 당시 버전에서는 나타나지 않던 문제입니다.

**수정** TensorFlow 보다 먼저 `torch._dynamo` 를 불러옵니다.

```python
# [워크북 패치] 최신 TensorFlow·PyTorch 조합의 LLVM 충돌 방지: 텐서플로보다 먼저 로드 (PATCHES.md 참고)
import torch._dynamo  # noqa: F401
```

**수정한 파일** (16개)

| 장 | 파일 |
|---|---|
| 5장 | `01_main-chapter-code/gpt_download.py`, `ch05.ipynb`, `exercise-solutions.ipynb` |
| 6장 | `01_main-chapter-code/gpt_download.py`, `ch06.ipynb`, `gpt_class_finetune.py`, `02_bonus_additional-experiments/{gpt_download.py, additional_experiments.py}`, `03_bonus_imdb-classification/{gpt_download.py, train_gpt.py}` |
| 7장 | `01_main-chapter-code/gpt_download.py`, `ch07.ipynb`, `gpt_instruction_finetuning.py`, `exercise_experiments.py` |
| 부록 E | `01_main-chapter-code/gpt_download.py`, `appendix-E.ipynb` |

슬라이드의 해당 코드에도 같은 줄이 들어 있습니다. Colab 에서 노트북을 열 때 `gpt_download.py` 를 원본 주소에서 `wget` 으로 받는 셀이 있으므로, 노트북 첫 셀의 `import torch._dynamo` 가 꼭 TensorFlow 보다 먼저 실행되게 하세요.

## 2. 환경 점검 스크립트의 requirements.txt (0장)

**증상** `python_environment_check.py` 실행 시 `FileNotFoundError: ... requirements.txt`

**원인** 점검 스크립트는 저장소 루트의 `requirements.txt` 를 읽는데, 길벗 저장소에는 이 파일이 없습니다.

**수정** 저장소 루트에 [requirements.txt](requirements.txt) 를 추가했습니다(0장 B-3 슬라이드와 같은 내용). 이 저장소를 클론했다면 그대로 실행됩니다.

## 3. 폴더 이름

원본의 `ch02`, `appendix-A`, `setup` 폴더를 이 저장소에서는 `Chapter02`, `AppendixA`, `Chapter00/setup` 으로 옮겼습니다. 노트북 안에서 원본 저장소 주소로 파일을 받는 `wget` 셀은 그대로 동작합니다. 슬라이드는 길벗 원본 저장소(`~/llm/080421/ch02/...`) 경로 기준으로 쓰여 있으니, 이 저장소를 쓸 때는 `ch02` → `Chapter02` 로 바꿔 읽으세요.

## 슬라이드에서 고친 점 (코드 검증 결과)

슬라이드 자체의 오류는 배포 전에 모두 고쳤습니다. 대표적인 것:

- 정의보다 먼저 호출하던 코드 순서 수정 (7장 collate 데모 등), 빠진 정의 보충 (4장 `GPT_CONFIG_124M`, 6장 분류 손실 함수, 부록 D `import math` 등)
- 출력 예시를 실제 실행 값으로 교체 (1장 토큰 수, 6장 파라미터 수 7,090,946 등)
- GPU 전용 코드에 `torch.cuda.is_available()` 조건 추가 (부록 A)
- 버전에 따라 달라지는 출력에 안내 문구 추가
