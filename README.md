# 밑바닥부터 만들면서 배우는 LLM — 실습 워크북

> **컴퓨터공학부 4학년 강의용 장별 실습 워크북**: 슬라이드 11개(353장), 개인 실습 44개, 빈칸 채우기, 확인 퀴즈, 과제
>
> [![Verify slide code](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/actions/workflows/verify.yml/badge.svg)](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/actions/workflows/verify.yml)
> [![Build slides](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/actions/workflows/slides.yml/badge.svg)](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/actions/workflows/slides.yml)
>
> 『밑바닥부터 만들면서 배우는 LLM』(세바스찬 라시카 지음, 박해선 옮김, 길벗)의 예제 코드([gilbutITbook/080421](https://github.com/gilbutITbook/080421))에 **슬라이드만 보고도 환경 구성과 실습을 끝까지 따라 할 수 있는** 워크북 자료를 더한 저장소입니다. 슬라이드의 모든 파이썬 코드는 직접 실행해 검증했고, 그 과정에서 찾은 문제는 [PATCHES.md](PATCHES.md)에 정리해 고쳤습니다.
>
> **학습 가이드**: 각 장 폴더의 `GUIDE.md`(예: [Chapter02/GUIDE.md](Chapter02/GUIDE.md))와 [위키](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/wiki)에서 학습 목표, 진행 순서, 실행 방법, 자주 발생하는 문제를 확인하세요. [장별 학습 이슈](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/issues?q=is%3Aissue+label%3A학습+sort%3Acreated-asc)의 체크리스트로 진도를 관리하고, 단계별 진행률은 [마일스톤](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/milestones)에서 봅니다.
>
> **설치 없이 실습**: [![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/NohYounghoon3651/llm-from-scratch-workbook) (Python 3.12 · CPU용 PyTorch · 실습 패키지 설치 완료). GPU가 필요한 5~7장은 슬라이드의 Colab 안내를 따르세요.
>
> **원본과 비교**: 길벗 예제 코드 원본은 [`original-080421`](https://github.com/NohYounghoon3651/llm-from-scratch-workbook/tree/original-080421) 브랜치에 있습니다. 바뀐 부분은 `git diff origin/original-080421 origin/main -- Chapter05` 처럼 장별로 확인하세요.
>
> **브랜치**: Git Flow를 따릅니다. `main`은 검증된 릴리스(태그 `vX.Y.Z`), `develop`은 통합 브랜치이며, 작업은 `feature/*`·`fix/*`·`docs/*` 브랜치에서 `develop`으로 PR을 올립니다. 커밋 메시지는 깃모지 규칙(`✨ feat: …`, `🐛 fix: …`, `📝 docs: …`)을 따릅니다. 자세한 내용은 [CONTRIBUTING.md](CONTRIBUTING.md)를 보세요.
>
> **출처와 라이선스**: 예제 코드는 세바스찬 라시카의 [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)를 박해선이 옮긴 길벗 저장소에서 가져왔으며 Apache License 2.0을 따릅니다. 이 저장소의 슬라이드와 워크북은 교재 본문을 옮기지 않고 강의용으로 새로 쓴 자료입니다. 교재 본문은 포함하지 않으니 책을 함께 보며 공부하세요. 자세한 내용은 [NOTICE.md](NOTICE.md)와 [LICENSE](LICENSE)를 참고하세요.

---

## 구성

| 장 | 주제 | 슬라이드 | 소요 | 실습 | 가이드 |
|---|---|---|---|---|---|
| 0장 | 실습 환경 구성 (WSL2 Ubuntu · uv · Colab) | [pptx](Chapter00/slides/Chapter00-slides.pptx) · [pdf](Chapter00/slides/Chapter00-slides.pdf) | 2~3시간 | 2 | [GUIDE](Chapter00/GUIDE.md) |
| 1장 | 대규모 언어 모델 이해하기 | [pptx](Chapter01/slides/Chapter01-slides.pptx) · [pdf](Chapter01/slides/Chapter01-slides.pdf) | 2시간 | 3 | [GUIDE](Chapter01/GUIDE.md) |
| 2장 | 텍스트 데이터 다루기 | [pptx](Chapter02/slides/Chapter02-slides.pptx) · [pdf](Chapter02/slides/Chapter02-slides.pdf) | 4시간 | 5 | [GUIDE](Chapter02/GUIDE.md) |
| 3장 | 어텐션 메커니즘 구현하기 | [pptx](Chapter03/slides/Chapter03-slides.pptx) · [pdf](Chapter03/slides/Chapter03-slides.pdf) | 6시간 | 5 | [GUIDE](Chapter03/GUIDE.md) |
| 4장 | 밑바닥부터 GPT 모델 구현하기 | [pptx](Chapter04/slides/Chapter04-slides.pptx) · [pdf](Chapter04/slides/Chapter04-slides.pdf) | 6시간 | 5 | [GUIDE](Chapter04/GUIDE.md) |
| 5장 | 레이블이 없는 데이터를 활용한 사전 훈련 | [pptx](Chapter05/slides/Chapter05-slides.pptx) · [pdf](Chapter05/slides/Chapter05-slides.pdf) | 8시간 | 5 | [GUIDE](Chapter05/GUIDE.md) |
| 6장 | 텍스트 분류를 위한 미세 튜닝 | [pptx](Chapter06/slides/Chapter06-slides.pptx) · [pdf](Chapter06/slides/Chapter06-slides.pdf) | 6시간 | 4 | [GUIDE](Chapter06/GUIDE.md) |
| 7장 | 지시를 따르도록 미세 튜닝하기 | [pptx](Chapter07/slides/Chapter07-slides.pptx) · [pdf](Chapter07/slides/Chapter07-slides.pdf) | 8시간 | 5 | [GUIDE](Chapter07/GUIDE.md) |
| 부록 A | 파이토치 소개 | [pptx](AppendixA/slides/AppendixA-slides.pptx) · [pdf](AppendixA/slides/AppendixA-slides.pdf) | 4시간 | 4 | [GUIDE](AppendixA/GUIDE.md) |
| 부록 D | 훈련 루프에 부가 기능 추가하기 | [pptx](AppendixD/slides/AppendixD-slides.pptx) · [pdf](AppendixD/slides/AppendixD-slides.pdf) | 3시간 | 3 | [GUIDE](AppendixD/GUIDE.md) |
| 부록 E | LoRA를 사용한 파라미터 효율적인 미세 튜닝 | [pptx](AppendixE/slides/AppendixE-slides.pptx) · [pdf](AppendixE/slides/AppendixE-slides.pdf) | 3시간 | 3 | [GUIDE](AppendixE/GUIDE.md) |

권장 진도: 부록 A는 2장 전에(파이토치가 처음인 경우), 부록 D는 5장 뒤에, 부록 E는 6장 뒤에 다룹니다.

```
llm-from-scratch-workbook/
├── ChapterXX/ · AppendixX/
│   ├── slides/              학생용 슬라이드 (pptx, pdf)
│   ├── workbook/chXX_slides.py   슬라이드 코드를 순서대로 모은 실행 스크립트
│   ├── GUIDE.md             장별 학습 가이드
│   └── 01_main-chapter-code/ …   길벗 원본 예제 코드 (보너스 폴더 포함)
├── Chapter00/setup/         원본 저장소의 환경 설정 자료
├── workbook/                장별 워크시트 (실습·빈칸·퀴즈·과제)
├── instructor/              강사용 슬라이드(정답 노트 포함)와 정답·해설
├── docs/wiki/               위키 원본 (main에 푸시하면 위키로 게시)
├── tools/slides/            슬라이드 빌드 (pptxgenjs, 덱 명세 = 원본)
├── tools/verify/            슬라이드 코드 자동 검증
├── tools/docs/              덱 명세에서 가이드·워크시트·정답 생성
├── requirements.txt         실습 패키지 (0장 B-3과 동일)
└── PATCHES.md               원본 대비 수정 사항
```

## 빠른 시작

### 로컬 (WSL2 Ubuntu 24.04, 권장)

자세한 과정은 [0장 슬라이드](Chapter00/slides/Chapter00-slides.pdf)에 화면 단위로 나와 있습니다.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh        # uv 설치
mkdir -p ~/llm && cd ~/llm
git clone https://github.com/NohYounghoon3651/llm-from-scratch-workbook.git
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r llm-from-scratch-workbook/requirements.txt
python llm-from-scratch-workbook/Chapter00/setup/02_installing-python-libraries/python_environment_check.py
jupyter lab
```

### Colab

각 장의 `01_main-chapter-code/*.ipynb` 를 GitHub에서 열고 주소의 `github.com` 을 `colab.research.google.com/github` 로 바꾸면 바로 열립니다. 런타임 유형을 **T4 GPU**로 바꾸고, 결과는 구글 드라이브에 저장하세요(0장 C 파트).

### Codespaces

위의 배지를 누르면 패키지가 설치된 개발 환경이 열립니다. CPU만 있으므로 2~4장, 부록 A·D와 5장 앞부분에 알맞습니다.

## 강의 운영

- **학생 배포**: `ChapterXX/slides` 와 `workbook/` 만 안내하면 됩니다. 학생용 슬라이드에는 정답 노트가 없습니다.
- **강사용**: `instructor/slides/*-instructor.pptx` 는 각 실습·빈칸·퀴즈 슬라이드의 발표자 노트에 정답과 해설이 있고, `instructor/answers/` 에 같은 내용이 마크다운으로 있습니다.
  > 저장소가 공개 상태이면 학생도 `instructor/` 를 볼 수 있습니다. 정답을 숨기려면 저장소를 비공개로 두거나 `instructor/` 를 별도 비공개 저장소로 옮기세요.
- **진도 관리**: 장별 학습 이슈(라벨 `학습`, `chXX`)에 실습 체크리스트가 있습니다. 학생은 저장소를 포크해 자기 이슈로 진도를 관리할 수 있습니다.
- **슬라이드 수정**: `tools/slides/decks/*.js` 를 고친 뒤 `cd tools/slides && npm install && node build.js ch02` 로 다시 빌드합니다. 가이드·워크시트·정답은 `node tools/docs/gen.js` 로 다시 생성합니다.

## 검증

슬라이드에 나오는 파이썬 코드 115개 조각을 슬라이드 순서대로 실행해 확인했습니다(2026년 11월, Python 3.12 · PyTorch 2.15 · TensorFlow 2.21 · tiktoken 0.12, CPU). 빈칸 채우기는 정답을 넣어 원본 구현과 결과가 같은지, 개인 실습 정답의 수치(파라미터 수 등)는 계산으로 확인했습니다. 결과와 한계는 위키의 [검증 보고서](docs/wiki/검증-보고서.md)를 보세요.

```bash
node tools/verify/extract.js                       # 슬라이드에서 코드 추출
python tools/verify/run_slides.py ch03             # 한 장 실행 (2·3·4장, 부록 A는 인터넷 없이 바로 실행)
python tools/verify/run_slides.py ch06 --quick     # 데이터를 줄여 빠르게 (GPT-2 가중치·데이터셋 다운로드 필요)
```

## 참고 저장소

- 길벗 예제 코드: <https://github.com/gilbutITbook/080421>
- 옮긴이(박해선) 저장소: <https://github.com/rickiepark/llm-from-scratch>
- 지은이(세바스찬 라시카) 저장소: <https://github.com/rasbt/LLMs-from-scratch>

원본 길벗 저장소의 README는 [UPSTREAM-README.md](UPSTREAM-README.md)에 그대로 두었습니다.
