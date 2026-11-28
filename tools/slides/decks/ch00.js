module.exports = {
  title: "0장 실습 환경 구성", short: "0장 실습 환경 구성",
  slides: [
    { type: "cover", kicker: "CHAPTER 0 · 실습 워크북", title: "실습 환경 구성\nWSL2 Ubuntu + Google Colab", subtitle: "모든 장의 실습을 시작하기 전에 개인 개발 환경을 완성하고 검증합니다", meta: "대상: 컴퓨터공학부 4학년  |  소요: 2~3시간  |  준비물: Windows 10/11 PC 또는 Google 계정", chips: ["WSL2", "uv/venv", "PyTorch", "Jupyter", "Colab"], hi: 0,
      notes: "첫 시간은 환경 구성만으로 끝날 수 있습니다. 학생들이 이 덱만 보고 따라 할 수 있도록 명령어를 모두 슬라이드에 넣었습니다. 끝나면 '환경 점검 결과 캡처'를 제출받아 전원 통과를 확인하세요." },
    { type: "cards", title: "이 장에서 완성할 것", tag: { text: "목표", kind: "concept" }, cards: [
      { h: "로컬 환경 (기본)", t: ["Windows + **WSL2 Ubuntu 24.04**", "uv로 만든 파이썬 가상환경", "VS Code 또는 JupyterLab에서 노트북 실행"] },
      { h: "클라우드 환경 (대안)", t: ["Google **Colab** 무료 GPU(T4)", "설치 없이 브라우저에서 실행", "GPU 없는 노트북 PC 학생 권장"] },
      { h: "워크북 저장소", t: ["`NohYounghoon3651/llm-from-scratch-workbook` 복제 (길벗 예제 + 워크북)", "장별 폴더·GUIDE·워크시트 구조 이해", "내 실습 폴더 `my-labs/` 분리"] },
      { h: "검증과 제출", t: ["`python_environment_check.py` 통과", "GPU 인식 여부 확인", "점검 결과 캡처 1장 제출"] },
    ] },
    { type: "table", title: "어떤 환경을 쓸까? 의사결정 표", lead: "두 환경 모두 이 과목의 모든 본문 코드를 실행할 수 있습니다. 7장(355M 모델 미세 튜닝)만 GPU를 강력히 권장합니다.",
      head: ["기준", "로컬 WSL2", "Google Colab"], colW: [2.6, 4.9, 4.6], rows: [
        ["설치 난이도", "중간 (1~2시간)", "없음"],
        ["GPU", "NVIDIA GPU가 있으면 사용, 없으면 CPU", "무료 T4 GPU (세션 시간 제한)"],
        ["파일 보존", "영구 보존", "세션 종료 시 삭제 → 드라이브 마운트 필요"],
        ["2~5장", "CPU로도 충분 (5장 학습 수 분)", "충분"],
        ["6장 분류 미세 튜닝", "CPU 약 10~20분 / GPU 1분 내외", "GPU 1분 내외"],
        ["7장 지시 미세 튜닝", "CPU는 매우 느림 (수십 분~1시간 이상)", "T4 GPU 권장 (수 분)"],
        ["추천 대상", "취업 포트폴리오·장기 개발 환경", "노트북 사양이 낮은 학생, 빠른 시작"],
      ], note: "시간은 장비에 따라 크게 달라지는 대략적인 값입니다. 첫 실습에서 각자 측정해 기록하게 하세요." },

    { type: "section", num: "A", title: "WSL2 Ubuntu 설치", desc: "Windows 안에 리눅스 개발 환경을 만듭니다. 이미 WSL2 Ubuntu 24.04가 있다면 파트 B로 건너뛰세요." },
    { type: "steps", title: "WSL2 설치 전체 흐름", steps: [
      { h: "Windows 확인", t: ["Windows 10 22H2 이상 또는 11", "BIOS 가상화(VT-x/AMD-V) 활성화"] },
      { h: "WSL 설치", t: ["관리자 PowerShell", "`wsl --install -d Ubuntu-24.04`", "재부팅"] },
      { h: "사용자 생성", t: ["첫 실행 시 리눅스 사용자명·비밀번호 입력", "Windows 계정과 별개"] },
      { h: "패키지 갱신", t: ["`sudo apt update`", "`sudo apt upgrade -y`"] },
      { h: "개발 도구", t: ["git, build-essential, curl", "VS Code + WSL 확장"] },
    ], foot: "확인 명령: PowerShell에서 `wsl -l -v` → Ubuntu-24.04 의 VERSION 값이 **2** 여야 합니다." },
    { type: "code", lang: "bash", file: "Windows PowerShell (관리자 권한)", title: "A-1. WSL2와 Ubuntu 24.04 설치", desc: "시작 메뉴 → PowerShell 우클릭 → **관리자 권한으로 실행** 후 순서대로 입력합니다.", code:
`# 1) 설치 가능한 배포판 목록 확인
$ wsl --list --online

# 2) WSL2 + Ubuntu 24.04 설치 (처음이면 재부팅 요구)
$ wsl --install -d Ubuntu-24.04

# 3) 재부팅 후 설치 상태 확인 (VERSION 열이 2인지)
$ wsl -l -v

# 4) 혹시 VERSION이 1이면 2로 변환
$ wsl --set-version Ubuntu-24.04 2

# 5) WSL 자체 업데이트 (GPU 지원 개선)
$ wsl --update`, points: [
      "설치 후 시작 메뉴에 **Ubuntu 24.04** 앱이 생깁니다",
      "첫 실행 때 만드는 사용자명은 영문 소문자로 (예: `student01`)",
      "비밀번호 입력 시 화면에 아무것도 표시되지 않는 것이 정상입니다",
      "회사·학교 PC는 가상화가 막혀 있을 수 있음 → BIOS 설정 또는 Colab 사용",
      "WSL 안의 홈 폴더: Windows 탐색기 주소창에 `\\\\wsl$` 입력",
    ] },
    { type: "code", lang: "bash", file: "Ubuntu 24.04 (WSL2) 터미널", title: "A-2. Ubuntu 기본 패키지 설치", desc: "이제부터는 **Ubuntu 터미널**에서 입력합니다. `$` 기호는 입력하지 않습니다.", code:
`# 패키지 목록 갱신 및 업그레이드
$ sudo apt update && sudo apt upgrade -y

# 빌드 도구, git, curl, unzip 설치
$ sudo apt install -y build-essential git curl wget unzip

# 버전 확인
$ git --version
$ python3 --version        # Ubuntu 24.04 기본: Python 3.12.x

# git 사용자 정보 등록 (본인 정보로)
$ git config --global user.name  "홍길동"
$ git config --global user.email "student@univ.ac.kr"

# 작업 폴더 만들기 (리눅스 홈 아래에 둘 것!)
$ mkdir -p ~/llm && cd ~/llm && pwd`, points: [
      "작업 폴더는 반드시 **리눅스 파일 시스템** (`~/llm`)에 만드세요",
      "- `/mnt/c/...` (Windows 드라이브)에서 작업하면 파일 입출력이 수 배 느립니다",
      "Ubuntu 24.04의 시스템 파이썬은 3.12이며, 시스템에 직접 `pip install` 하면 **externally-managed-environment** 오류가 납니다 → 다음 파트의 가상환경 사용",
      "`pwd` 결과가 `/home/<사용자>/llm` 이면 성공",
    ] },
    { type: "code", lang: "bash", file: "Ubuntu 24.04 (WSL2) 터미널", title: "A-3. (GPU 보유자) NVIDIA GPU 연결 확인", desc: "WSL2는 **Windows용 NVIDIA 드라이버**를 그대로 사용합니다. 리눅스 안에 드라이버를 따로 설치하지 마세요.", code:
`# 1) Windows에 최신 NVIDIA 그래픽 드라이버 설치 (GeForce Experience / 공식 사이트)
#    → 설치 후 Windows 재부팅

# 2) WSL 터미널에서 GPU가 보이는지 확인
$ nvidia-smi

# 정상이면 GPU 이름, 드라이버 버전, CUDA Version 이 표로 출력됨
# 예) NVIDIA GeForce RTX 4060 | Driver 5xx.xx | CUDA Version 12.x

# 3) 명령을 찾을 수 없다면
$ ls /usr/lib/wsl/lib/ | grep nvidia      # libnvidia-*.so 파일이 있어야 함
$ wsl --update                             # (PowerShell에서) 후 wsl --shutdown`, points: [
      "**절대** `sudo apt install nvidia-driver-xxx` 를 실행하지 마세요 (WSL GPU 연결이 깨질 수 있음)",
      "PyTorch는 CUDA 런타임을 내장한 휠로 설치되므로 **CUDA Toolkit 별도 설치 불필요**",
      "GPU가 없는 PC는 이 슬라이드를 건너뛰고 CPU로 진행합니다",
      "`nvidia-smi` 출력 화면을 캡처해 두세요 (제출물에 포함)",
    ] },

    { type: "section", num: "B", title: "파이썬 가상환경과 패키지", desc: "uv로 프로젝트 전용 가상환경을 만들고 PyTorch·tiktoken 등 필요한 패키지를 설치합니다." },
    { type: "bullets", title: "왜 가상환경과 uv인가", lead: "프로젝트마다 패키지 버전을 분리해야 '내 PC에서는 되는데요' 문제가 사라집니다.", bullets: [
      "**가상환경(venv)**: 프로젝트 폴더 안에 독립된 파이썬과 패키지 공간을 만든다",
      "**uv**: Rust로 작성된 파이썬 패키지·환경 관리 도구, pip보다 10배 이상 빠름",
      "- `uv venv` → 가상환경 생성, `uv pip install` → pip와 같은 사용법",
      "- 원저자 저장소의 설치 안내도 uv 사용을 권장",
      "uv가 어렵다면 표준 도구 `python3 -m venv .venv` + `pip` 로 대체해도 됩니다",
      "가상환경을 **활성화한 터미널**에서만 설치한 패키지가 보입니다 → 프롬프트 앞 `(.venv)` 표시 확인 습관",
    ], side: { title: "기억할 3가지 명령", text: ["`source .venv/bin/activate` 활성화", "`deactivate` 비활성화", "`which python` 현재 파이썬 위치 확인 → `.../llm/.venv/bin/python` 이어야 함"] } },
    { type: "code", lang: "bash", title: "B-1. uv 설치와 가상환경 만들기", code:
`# uv 설치 (공식 설치 스크립트)
$ curl -LsSf https://astral.sh/uv/install.sh | sh
$ source ~/.bashrc          # PATH 반영 (또는 터미널 재시작)
$ uv --version

# 실습 폴더로 이동 후 파이썬 3.12 가상환경 생성
$ cd ~/llm
$ uv venv --python 3.12 .venv

# 가상환경 활성화 → 프롬프트 앞에 (.venv) 표시
$ source .venv/bin/activate
(.venv) $ which python
/home/student01/llm/.venv/bin/python

# ---- uv 없이 표준 도구로 할 때 ----
$ sudo apt install -y python3-venv python3-pip
$ python3 -m venv .venv && source .venv/bin/activate`, points: [
      "`uv venv --python 3.12` 는 필요한 경우 해당 버전 파이썬을 자동으로 내려받습니다",
      "터미널을 새로 열 때마다 `source .venv/bin/activate` 를 다시 실행해야 합니다",
      "편의 설정: `echo 'source ~/llm/.venv/bin/activate' >> ~/.bashrc`",
      "가상환경 폴더 `.venv` 는 git에 올리지 않습니다 (`.gitignore`)",
    ] },
    { type: "code", lang: "bash", title: "B-2. 워크북 저장소 복제와 폴더 구조", code:
`(.venv) $ cd ~/llm

# 이 과목의 워크북 저장소 (길벗 예제 코드 + 가이드·워크시트·검증 도구)
(.venv) $ git clone https://github.com/NohYounghoon3651/llm-from-scratch-workbook.git

# (선택) 원본 저장소들 - 비교·보너스 자료용
(.venv) $ git clone https://github.com/gilbutITbook/080421.git
(.venv) $ git clone --depth 1 https://github.com/rasbt/LLMs-from-scratch.git

# 내 실습 전용 폴더 (저장소 파일은 수정하지 않기!)
(.venv) $ mkdir -p my-labs && ls
080421  LLMs-from-scratch  llm-from-scratch-workbook  my-labs

(.venv) $ ls llm-from-scratch-workbook
AppendixA  AppendixD  AppendixE  Chapter00 ... Chapter07
CONTRIBUTING.md  LICENSE  NOTICE.md  PATCHES.md  README.md
docs  instructor  requirements.txt  tools  workbook

(.venv) $ ls llm-from-scratch-workbook/Chapter02
01_main-chapter-code  02_bonus_bytepair-encoder  ...
GUIDE.md  README.md  workbook`, points: [
      "`ChapterXX/01_main-chapter-code/` = 책 본문 코드 (길벗 예제)",
      "`02_`, `03_` … 폴더 = 책에 없는 **보너스 자료**",
      "`ChapterXX/GUIDE.md` = 장별 학습 가이드, `ChapterXX/workbook/chXX_slides.py` = 이 슬라이드의 코드 전체",
      "`workbook/chXX-워크시트.md` = 실습·빈칸·퀴즈 기록지",
      "실습은 노트북을 `my-labs/chXX/` 로 **복사한 뒤** 진행하면 `git pull` 충돌이 없습니다",
    ] },
    { type: "code", lang: "bash", title: "B-3. 필수 패키지 설치", desc: "아래 내용으로 `~/llm/requirements.txt` 파일을 만든 뒤 한 번에 설치합니다.", code:
`(.venv) $ cat > requirements.txt << 'EOF'
torch>=2.3.0          # 딥러닝 프레임워크 (리눅스 휠에 CUDA 런타임 포함)
jupyterlab>=4.0       # 노트북 실행 환경
tiktoken>=0.5.1       # GPT-2 BPE 토크나이저 (2장~)
matplotlib>=3.7.1     # 그래프 (4장~)
numpy>=1.26           # 수치 계산
pandas>=2.2.1         # 데이터셋 로딩 (6장)
tqdm>=4.66.1          # 진행 표시줄 (5장~)
tensorflow>=2.18.0    # OpenAI GPT-2 가중치 파일 읽기 (5~7장)
psutil>=5.9.5         # Ollama 실행 확인 (7장)
EOF

(.venv) $ uv pip install -r requirements.txt

# 설치 확인
(.venv) $ python -c "import torch, tiktoken; print(torch.__version__, tiktoken.__version__)"`, points: [
      "tensorflow는 용량이 커서(수백 MB) 설치에 시간이 걸립니다",
      "tensorflow는 GPT-2 **원본 체크포인트를 읽는 용도**로만 쓰입니다 (학습은 PyTorch)",
      "uv가 없다면 `pip install -r requirements.txt`",
      "설치 중 네트워크 오류가 나면 같은 명령을 다시 실행하면 이어서 설치됩니다",
    ] },
    { type: "code", lang: "bash", title: "B-4. 환경 점검 스크립트 실행", desc: "저장소의 `Chapter00/setup/02_installing-python-libraries/python_environment_check.py` 로 버전을 자동 점검합니다.", code:
`# 점검 스크립트는 저장소 루트의 requirements.txt 를 읽음 (워크북 저장소에 포함)
(.venv) $ cd ~/llm/llm-from-scratch-workbook/Chapter00/setup/02_installing-python-libraries
(.venv) $ python python_environment_check.py
[OK] Your Python version is 3.12.x
[OK] torch 2.x.x
[OK] jupyterlab 4.x.x
[OK] tiktoken 0.x.x
...
[OK] tensorflow 2.x.x
[OK] psutil 7.x.x

# GPU / 장치 확인
(.venv) $ python - << 'EOF'
import torch
print("PyTorch:", torch.__version__)
print("CUDA 사용 가능:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
x = torch.rand(3, 3)
print("행렬곱 테스트:", (x @ x).shape)
EOF`, points: [
      "모든 줄이 `[OK]` 이면 통과, `[FAIL]` 이 있으면 해당 패키지를 다시 설치",
      "길벗 원본 저장소(080421)에서 실행하면 `requirements.txt` 가 없어 `FileNotFoundError` 가 납니다 → 워크북 저장소에서 실행 (PATCHES.md 2번)",
      "`CUDA 사용 가능: False` 는 GPU 없는 PC에서 정상입니다",
      "출력 전체를 캡처 → **제출물**",
    ] },
    { type: "code", lang: "bash", title: "B-5. JupyterLab / VS Code로 노트북 실행", code:
`# 방법 1) JupyterLab (브라우저)
(.venv) $ cd ~/llm
(.venv) $ jupyter lab --no-browser
#   출력된 http://localhost:8888/lab?token=... 주소를 Windows 브라우저에 붙여넣기

# 방법 2) VS Code (권장)
#   1. Windows에 VS Code 설치 → 확장: "WSL", "Python", "Jupyter"
#   2. Ubuntu 터미널에서 실행
(.venv) $ cd ~/llm && code .
#   3. 왼쪽 아래 초록색 표시가 "WSL: Ubuntu-24.04" 인지 확인
#   4. .ipynb 열기 → 오른쪽 위 "Select Kernel" → .venv (Python 3.12) 선택

# 노트북 커널에 가상환경이 안 보이면
(.venv) $ uv pip install ipykernel
(.venv) $ python -m ipykernel install --user --name llm --display-name "LLM (.venv)"`, points: [
      "VS Code는 WSL 안의 파일을 직접 편집하고, 터미널·디버거까지 통합됩니다",
      "커널을 잘못 고르면 `ModuleNotFoundError: torch` 가 납니다 → 커널이 `.venv` 인지 먼저 확인",
      "JupyterLab 종료: 터미널에서 `Ctrl + C` 두 번",
    ] },

    { type: "code", lang: "bash", title: "B-6. 내 실습 기록 저장소 만들기 (GitHub)", desc: "`my-labs` 를 내 GitHub 비공개 저장소로 관리하면 어느 PC·Colab에서든 이어서 공부하고 진도를 남길 수 있습니다.", code:
`# 1) GitHub CLI 설치와 로그인 (한 번만)
$ sudo apt install -y gh
$ gh auth login          # GitHub.com → HTTPS → 브라우저로 로그인

# 2) my-labs 를 git 저장소로 만들기
$ cd ~/llm/my-labs
$ git init -b main
$ printf '%s\\n' .ipynb_checkpoints/ '*.pth' '*.pt' gpt2/ __pycache__/ > .gitignore
$ git add . && git commit -m "0장: 실습 환경 구성"

# 3) 내 계정에 비공개 저장소로 올리기
$ gh repo create my-llm-labs --private --source . --push

# 4) 매 실습이 끝날 때마다
$ git add . && git commit -m "2장 실습 2-1 완료" && git push

# 5) 워크북 저장소 업데이트 받기 (실습 전 매번)
$ cd ~/llm/llm-from-scratch-workbook && git pull`, points: [
      "**모델 가중치(.pth, gpt2/)는 커밋하지 않습니다** — 수백 MB~GB라 GitHub에 올라가지 않음",
      "워크시트(`workbook/chXX-워크시트.md`)를 `my-labs/chXX/` 로 복사해 답을 적고 함께 커밋",
      "학습 이슈의 체크리스트를 내 저장소 이슈로 복사해 두면 진도표로 쓸 수 있습니다",
      "Colab에서는 드라이브에 저장한 뒤 노트북만 내려받아 커밋",
    ] },
    { type: "section", num: "C", title: "Google Colab 환경", desc: "설치 없이 브라우저에서 실습합니다. 무료 GPU를 쓸 수 있지만 세션이 끝나면 파일이 사라지므로 드라이브 연결이 필수입니다." },
    { type: "steps", title: "Colab에서 장별 노트북 열기", steps: [
      { h: "노트북 열기", t: ["GitHub 노트북 주소의 **github.com** 을 **colab.research.google.com/github** 로 바꿔 열기", "[예: 5장 노트북](https://colab.research.google.com/github/NohYounghoon3651/llm-from-scratch-workbook/blob/main/Chapter05/01_main-chapter-code/ch05.ipynb)"] },
      { h: "사본 저장", t: ["파일 → **드라이브에 사본 저장**", "내 드라이브의 Colab Notebooks에 저장됨"] },
      { h: "GPU 켜기", t: ["런타임 → 런타임 유형 변경", "하드웨어 가속기 **T4 GPU**"] },
      { h: "의존 파일 준비", t: ["노트북 안의 `!wget ... previous_chapters.py` 셀 실행", "`!pip install tiktoken` 등"] },
      { h: "결과 보존", t: ["드라이브 마운트 후 모델·결과를 드라이브에 저장"] },
    ], foot: "Colab은 일정 시간 미사용 또는 최대 사용 시간을 넘기면 런타임이 초기화됩니다. 학습된 모델 파일(.pth)은 반드시 드라이브로 복사하세요." },
    { type: "code", title: "C-1. Colab 첫 셀 템플릿", desc: "각 장 노트북 맨 위에 아래 셀을 추가해 두면 매번 같은 준비를 자동으로 합니다.", file: "Colab 첫 번째 셀", code:
`# 1) 필요한 패키지 설치 (Colab에는 torch, numpy, pandas, matplotlib, tensorflow 기본 설치)
!pip -q install tiktoken

# 2) 구글 드라이브 연결 → 결과 영구 보존
from google.colab import drive
drive.mount('/content/drive')

import os
WORK = "/content/drive/MyDrive/llm-labs"
os.makedirs(WORK, exist_ok=True)
os.chdir(WORK)                      # 이후 저장되는 파일은 드라이브에 남음
print("작업 폴더:", os.getcwd())

# 3) 장치 확인
import torch
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))   # 예: Tesla T4`, points: [
      "`!` 로 시작하는 줄은 셸 명령입니다 (로컬 노트북에서는 `%pip install` 권장)",
      "드라이브 연결 시 구글 계정 권한 허용 팝업이 뜹니다",
      "작업 폴더를 드라이브로 바꿔 두면 GPT-2 가중치(약 500MB~1.4GB)도 한 번만 받으면 됩니다",
      "학교 계정 Colab이 막혀 있으면 개인 구글 계정 사용",
    ] },

    { type: "section", num: "D", title: "환경 검증 실습과 제출", desc: "학생 개인별로 환경을 검증하고, 첫 PyTorch 코드를 실행해 결과를 제출합니다." },
    { type: "lab", id: "0-1", title: "내 실습 환경 점검표 완성", goal: "로컬(WSL2) 또는 Colab 중 하나 이상에서 모든 패키지가 정상 동작함을 증명한다",
      steps: ["`~/llm/my-labs/ch00/` 폴더 생성 (Colab은 드라이브의 `llm-labs/ch00`)", "새 노트북 `env_check.ipynb` 생성, 커널은 `.venv` 선택", "첫 셀: torch·tiktoken·matplotlib·pandas·tensorflow 버전 출력", "둘째 셀: `torch.cuda.is_available()` 와 장치 이름 출력", "셋째 셀: 1000×1000 행렬곱을 CPU와 (가능하면) GPU에서 실행하고 시간 비교", "마크다운 셀에 내 PC 사양 (CPU, RAM, GPU 유무) 기록"],
      check: ["버전 5개가 모두 출력됨", "CUDA 결과가 내 장비 상태와 일치", "행렬곱 시간 측정값 기록", "노트북이 오류 없이 위→아래 재실행됨 (Restart & Run All)"],
      submit: "`env_check.ipynb` + 실행 화면 캡처 1장",
      answer: "시간 측정 예시 코드:\nimport time, torch\nx=torch.rand(1000,1000)\nt=time.time(); y=x@x; print(time.time()-t)\nGPU는 x=x.to('cuda'); torch.cuda.synchronize()를 앞뒤로 호출해야 정확합니다. 첫 GPU 호출은 초기화 시간이 포함되므로 두 번째 측정값을 쓰게 하세요." },
    { type: "codeout", title: "실습 0-1 참고 코드: CPU vs GPU 행렬곱", file: "my-labs/ch00/env_check.ipynb", code:
`import time
import torch

def bench(device, n=1000, repeat=5):
    x = torch.rand(n, n, device=device)
    _ = x @ x                      # 워밍업 (GPU 초기화 시간 제외)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeat):
        y = x @ x
    if device == "cuda":
        torch.cuda.synchronize()   # GPU 연산 완료까지 대기
    return (time.perf_counter() - t0) / repeat

print(f"CPU : {bench('cpu')*1000:.2f} ms")
if torch.cuda.is_available():
    print(f"GPU : {bench('cuda')*1000:.2f} ms")`, out:
`CPU : 18.42 ms
GPU : 0.31 ms

# 수치는 장비마다 다릅니다
# (예: 노트북 CPU vs RTX 계열 GPU)`, check: "GPU는 연산을 비동기로 실행하므로 `torch.cuda.synchronize()` 없이 재면 실제보다 훨씬 빠르게 측정됩니다. 왜 그런지 마크다운 셀에 한 줄로 설명해 보세요." },
    { type: "lab", id: "0-2", title: "저장소 탐색 미션", goal: "앞으로 사용할 예제 코드의 위치와 역할을 스스로 찾을 수 있다",
      steps: ["`llm-from-scratch-workbook/` 의 장별 폴더(`ChapterXX`, `AppendixX`)를 열어 `01_main-chapter-code` 안 파일 목록을 확인", "각 장에서 **본문 노트북**, **해답 노트북**, **.py 모듈** 파일명을 표로 정리", "`Chapter05` 폴더의 보너스 폴더 이름을 모두 적고, 가장 흥미로운 것 1개 선택", "`git log --oneline | head -5` 로 최근 변경 이력 확인", "`git pull` 로 최신 코드 받기 (실습 전 매번)"],
      check: ["장별 파일 표 완성 (2~7장, 부록 A·D·E)", "보너스 자료 1개 선택 이유 작성", "원본 폴더를 직접 수정하지 않았음 (`git status` 가 clean)"],
      submit: "마크다운 표 (`repo_map.md`)",
      answer: "기대 답: ch02~ch07 각각 chXX.ipynb, exercise-solutions.ipynb, previous_chapters.py(ch04부터), gpt_download.py(ch05~07), ch05: gpt_train.py/gpt_generate.py, ch06: gpt_class_finetune.py, ch07: gpt_instruction_finetuning.py, ollama_evaluate.py. 부록 A: code-part1/2.ipynb, DDP-script.py." },
    { type: "trouble", rows: [
      ["`WslRegisterDistribution failed 0x80370102`", "BIOS 가상화 꺼짐", "BIOS에서 Intel VT-x / AMD SVM 활성화, Windows 기능 '가상 머신 플랫폼' 켜기"],
      ["`error: externally-managed-environment`", "시스템 파이썬에 pip 설치 시도", "가상환경 활성화 후 설치 (`source .venv/bin/activate`)"],
      ["`ModuleNotFoundError: No module named 'torch'`", "노트북 커널이 가상환경이 아님", "커널을 `.venv` 로 변경, `which python` 확인"],
      ["`nvidia-smi: command not found`", "Windows 드라이버 미설치/구버전", "Windows용 최신 NVIDIA 드라이버 설치 → `wsl --shutdown` 후 재시작"],
      ["`torch.cuda.is_available()` 가 False", "CPU 전용 torch 설치 또는 GPU 미인식", "`nvidia-smi` 먼저 확인, `uv pip install --force-reinstall torch`"],
      ["Jupyter 주소가 브라우저에서 안 열림", "포트 충돌/방화벽", "`jupyter lab --no-browser --port 8890` 로 다른 포트 사용"],
      ["`/mnt/c/...` 에서 매우 느림", "Windows 파일시스템 경유", "작업 폴더를 `~/llm` 로 이동"],
      ["Colab에서 파일이 사라짐", "런타임 초기화", "드라이브 마운트 후 `WORK` 폴더에 저장"],
      ["5~7장 훈련 중 `LLVM ERROR ... CommandLine options`", "최신 TensorFlow·PyTorch의 LLVM 충돌", "텐서플로 import 전에 `import torch._dynamo` (해당 장 슬라이드에 반영)"],
    ] },
    { type: "quiz", qs: [
      { q: "WSL2에서 GPU를 쓰려면 NVIDIA 드라이버를 Windows와 Ubuntu 중 어디에 설치해야 할까요?", a: "Windows에만 설치합니다. WSL2는 Windows 드라이버를 /usr/lib/wsl/lib로 연결해 사용합니다." },
      { q: "작업 폴더를 `/mnt/c/Users/...` 가 아닌 `~/llm` 에 두는 이유는?", a: "Windows 파일 시스템을 거치는 9P 프로토콜 때문에 I/O가 매우 느리기 때문입니다." },
      { q: "이 과목에서 tensorflow를 설치하는 이유는 무엇일까요?", a: "OpenAI가 공개한 GPT-2 원본 가중치가 텐서플로 체크포인트 형식이라 이를 읽기 위해서입니다. 모델 구현·학습은 PyTorch로 합니다." },
      { q: "GPU 시간 측정 시 `torch.cuda.synchronize()` 가 필요한 이유는?", a: "CUDA 연산은 비동기로 큐에 들어가므로, 완료를 기다리지 않으면 실행 시간이 아닌 '요청 시간'만 측정되기 때문입니다." },
    ] },
    { type: "summary", items: [
      "WSL2 Ubuntu 24.04 설치 → `wsl -l -v` 에서 VERSION 2 확인",
      "작업 폴더는 리눅스 홈 `~/llm` 에, 가상환경은 `uv venv` 로",
      "필수 패키지: torch, tiktoken, matplotlib, pandas, tqdm, tensorflow, jupyterlab",
      "GPU는 Windows 드라이버만 설치, `nvidia-smi` 로 확인",
      "Colab은 T4 GPU + 드라이브 마운트로 결과 보존",
      "원본 저장소는 수정하지 않고 `my-labs/` 에서 실습",
    ], next: "1장에서는 LLM이 무엇이고, 이 과목에서 어떤 순서로 GPT 모델을 직접 만들어 갈지 전체 지도를 그립니다." },
    { type: "credits" },
  ],
};
