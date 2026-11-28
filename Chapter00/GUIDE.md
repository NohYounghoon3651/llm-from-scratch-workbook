# 0장 실습 환경 구성 — 학습 가이드

> 모든 장의 실습을 시작하기 전에 개인 개발 환경을 완성하고 검증합니다

대상: 컴퓨터공학부 4학년 · 소요: 2~3시간 · 준비물: Windows 10/11 PC 또는 Google 계정

## 자료

| 자료 | 위치 |
|---|---|
| 슬라이드 (학생용) | [slides/Chapter00-slides.pptx](slides/Chapter00-slides.pptx) · [PDF](slides/Chapter00-slides.pdf) |
| 슬라이드 코드 스크립트 | [workbook/ch00_slides.py](workbook/ch00_slides.py) |
| 워크시트 | [../workbook/ch00-워크시트.md](../workbook/ch00-워크시트.md) |

## 진행 순서

A. **WSL2 Ubuntu 설치** — Windows 안에 리눅스 개발 환경을 만듭니다. 이미 WSL2 Ubuntu 24.04가 있다면 파트 B로 건너뛰세요.
B. **파이썬 가상환경과 패키지** — uv로 프로젝트 전용 가상환경을 만들고 PyTorch·tiktoken 등 필요한 패키지를 설치합니다.
C. **Google Colab 환경** — 설치 없이 브라우저에서 실습합니다. 무료 GPU를 쓸 수 있지만 세션이 끝나면 파일이 사라지므로 드라이브 연결이 필수입니다.
D. **환경 검증 실습과 제출** — 학생 개인별로 환경을 검증하고, 첫 PyTorch 코드를 실행해 결과를 제출합니다.

## 실행 방법

슬라이드의 **실습 준비** 장표대로 작업 폴더를 만든 뒤, 노트북에 셀을 하나씩 옮겨 실행하는 것이 기본입니다. 한 번에 확인하려면:

```bash
source ~/llm/.venv/bin/activate
cd ~/llm/my-labs/ch00          # 실습 준비 슬라이드에서 만든 폴더
python ~/llm/llm-from-scratch-workbook/Chapter00/workbook/ch00_slides.py
```

## 개인 실습

| 번호 | 실습 | 제출물 |
|---|---|---|
| 0-1 | 내 실습 환경 점검표 완성 | `env_check.ipynb` + 실행 화면 캡처 1장 |
| 0-2 | 저장소 탐색 미션 | 마크다운 표 (`repo_map.md`) |

## 자주 발생하는 문제

| 증상 | 원인 | 해결 |
|---|---|---|
| `WslRegisterDistribution failed 0x80370102` | BIOS 가상화 꺼짐 | BIOS에서 Intel VT-x / AMD SVM 활성화, Windows 기능 '가상 머신 플랫폼' 켜기 |
| `error: externally-managed-environment` | 시스템 파이썬에 pip 설치 시도 | 가상환경 활성화 후 설치 (`source .venv/bin/activate`) |
| `ModuleNotFoundError: No module named 'torch'` | 노트북 커널이 가상환경이 아님 | 커널을 `.venv` 로 변경, `which python` 확인 |
| `nvidia-smi: command not found` | Windows 드라이버 미설치/구버전 | Windows용 최신 NVIDIA 드라이버 설치 → `wsl --shutdown` 후 재시작 |
| `torch.cuda.is_available()` 가 False | CPU 전용 torch 설치 또는 GPU 미인식 | `nvidia-smi` 먼저 확인, `uv pip install --force-reinstall torch` |
| Jupyter 주소가 브라우저에서 안 열림 | 포트 충돌/방화벽 | `jupyter lab --no-browser --port 8890` 로 다른 포트 사용 |
| `/mnt/c/...` 에서 매우 느림 | Windows 파일시스템 경유 | 작업 폴더를 `~/llm` 로 이동 |
| Colab에서 파일이 사라짐 | 런타임 초기화 | 드라이브 마운트 후 `WORK` 폴더에 저장 |
| 5~7장 훈련 중 `LLVM ERROR ... CommandLine options` | 최신 TensorFlow·PyTorch의 LLVM 충돌 | 텐서플로 import 전에 `import torch._dynamo` (해당 장 슬라이드에 반영) |

## 정리

- WSL2 Ubuntu 24.04 설치 → `wsl -l -v` 에서 VERSION 2 확인
- 작업 폴더는 리눅스 홈 `~/llm` 에, 가상환경은 `uv venv` 로
- 필수 패키지: torch, tiktoken, matplotlib, pandas, tqdm, tensorflow, jupyterlab
- GPU는 Windows 드라이버만 설치, `nvidia-smi` 로 확인
- Colab은 T4 GPU + 드라이브 마운트로 결과 보존
- 원본 저장소는 수정하지 않고 `my-labs/` 에서 실습

**다음:** 1장에서는 LLM이 무엇이고, 이 과목에서 어떤 순서로 GPT 모델을 직접 만들어 갈지 전체 지도를 그립니다.
