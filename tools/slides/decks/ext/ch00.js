// 0장 확장: 실습 환경 — 리눅스·깃·주피터 기초, 문제 해결, 연습문제 (강의용으로 새로 작성)
module.exports = {
  start: [
    { type: "flow", title: "0장에서 완성할 환경 구조", vertical: true, nodes: [{ t: "Windows 11", sub: "브라우저, VS Code" }, { t: "WSL2 Ubuntu 24.04", sub: "리눅스 커널" }, { t: "uv 가상환경 ~/llm/.venv", sub: "Python 3.12, PyTorch …" }, { t: "워크북 저장소 + my-labs", sub: "코드와 실습 결과" }, { t: "JupyterLab / VS Code", sub: "노트북 실행" }],
      frames: [{ hl: 1, h: "왜 WSL2?", text: ["리눅스 도구(bash, apt)를 그대로 사용", "딥러닝 자료·명령이 대부분 리눅스 기준"] }, { hl: 2, h: "왜 가상환경?", text: ["과목별 패키지 버전 분리", "망가지면 지우고 다시 만들면 됨"] }, { hl: 4, h: "어디서 코드를 쓰나", text: ["브라우저 JupyterLab 또는 VS Code 의 WSL 연결"] }] },
  ],
  "S:A": [
    { type: "table", title: "리눅스 필수 명령 12개", head: ["명령", "뜻", "예"], colW: [2.2, 4.2, 5.9],
      rows: [["pwd", "현재 위치", "`pwd`"], ["ls -la", "파일 목록 (숨김 포함)", "`ls -la ~/llm`"], ["cd", "폴더 이동", "`cd ~/llm/my-labs`"], ["mkdir -p", "폴더 만들기", "`mkdir -p my-labs/ch02`"], ["cp / mv", "복사 / 이동·이름 변경", "`cp a.txt b/`"], ["rm -r", "삭제 (되돌릴 수 없음)", "`rm -r tmp/`"], ["cat / less", "파일 내용 보기", "`less README.md`"], ["nano", "간단한 편집기", "`nano notes.txt`"], ["which", "명령 위치", "`which python`"], ["df -h / free -h", "디스크 / 메모리", "`free -h`"], ["nvidia-smi", "GPU 상태", "`nvidia-smi`"], ["history", "입력한 명령 목록", "`history | tail`"]] },
    { type: "bullets", title: "경로 감각 익히기", bullets: ["`~` = 내 홈 폴더 (/home/사용자이름)", "`.` = 현재 폴더, `..` = 상위 폴더", "WSL 에서 윈도 C 드라이브: `/mnt/c/Users/…` (느리므로 실습은 홈 폴더에서)", "윈도 탐색기에서 WSL 파일 보기: 주소창에 `\\\\wsl$`", "탭 키 자동 완성으로 오타 줄이기"] },
    { type: "exercise", id: "0-A", title: "명령어 연습", q: ["다음을 순서대로 실행하고 결과를 캡처하세요.", "① 홈에 `practice/a/b` 폴더를 한 번에 만들기 ② `b` 안에 hello.txt 를 만들고 'hi' 쓰기 ③ 파일을 `a` 로 옮기기 ④ `practice` 폴더 통째로 지우기"], hint: ["mkdir -p, echo 'hi' > 파일, mv, rm -r"],
      answer: "mkdir -p ~/practice/a/b; echo 'hi' > ~/practice/a/b/hello.txt; mv ~/practice/a/b/hello.txt ~/practice/a/; rm -r ~/practice" },
  ],
  "S:B": [
    { type: "cards", title: "pip, uv, conda 비교", cards: [
      { h: "pip + venv", t: ["파이썬 기본 도구", "느리지만 어디서나 동작"] },
      { h: "uv (이 과목)", t: ["Rust 로 만든 빠른 설치 도구", "`uv venv`, `uv pip install`", "pip 명령과 거의 같음"] },
      { h: "conda", t: ["파이썬 외 라이브러리까지 관리", "용량이 크고 느림", "기존 사용자는 그대로 써도 됨"] }] },
    { type: "table", title: "가상환경 문제 해결", head: ["증상", "원인", "해결"], colW: [3.6, 4.2, 4.5],
      rows: [["패키지를 설치했는데 import 오류", "다른 파이썬에 설치됨", "`which python` 이 .venv 인지 확인"], ["프롬프트에 (.venv) 없음", "활성화 안 함", "`source ~/llm/.venv/bin/activate`"], ["주피터에서 패키지 없음", "커널이 다른 환경", "ipykernel 등록 후 커널 선택"], ["환경이 꼬임", "버전 충돌", "`rm -rf .venv` 후 다시 생성"]] },
    { type: "flow", title: "git 기본 흐름", nodes: [{ t: "git clone", sub: "처음 한 번" }, { t: "git pull", sub: "업데이트 받기" }, { t: "작업" }, { t: "git add · commit", sub: "내 저장소" }, { t: "git push", sub: "GitHub 에 올리기" }],
      frames: [{ hl: 1, text: ["워크북 저장소는 실습 전마다 git pull", "워크북 저장소의 파일은 직접 고치지 않기 → 충돌 방지"] }, { hl: 3, text: ["내 실습은 my-labs 저장소에서만 커밋", "B-6 슬라이드 참고"] }] },
    { type: "exercise", id: "0-B", title: "커널 확인", q: ["JupyterLab 노트북에서 현재 커널이 과목 가상환경인지 확인하는 코드 한 줄을 쓰세요."], hint: ["sys.executable"],
      answer: "import sys; print(sys.executable) → /home/사용자/llm/.venv/bin/python 이면 정상" },
  ],
  "S:C": [
    { type: "table", title: "Colab 사용 팁", head: ["상황", "방법"], colW: [4, 8.3],
      rows: [["GPU 켜기", "런타임 → 런타임 유형 변경 → T4 GPU"], ["파일 유지", "drive.mount 후 /content/drive/MyDrive 에 저장"], ["패키지 설치", "`!pip install tiktoken` (런타임마다 다시)"], ["세션 끊김 대비", "체크포인트를 드라이브에 주기적으로 저장"], ["사용 한도", "무료 GPU 는 시간·횟수 제한, 쓰지 않을 때 런타임 해제"]] },
    { type: "bullets", title: "로컬과 Colab 을 오가며 작업하기", bullets: ["코드는 GitHub(my-labs)로 동기화", "큰 파일(가중치)은 드라이브에, 작은 결과는 git 에", "같은 시드·버전이면 결과가 거의 같음 (GPU 는 소수점 차이 가능)", "노트북 첫 셀에 버전 출력 → 결과 비교 시 근거", "실습 보고서에 실행 환경 표기"] },
  ],
  "S:D": [
    { type: "deriv", title: "환경 점검 순서 정리", lines: [
      { eq: "wsl -l -v → VERSION 2", why: "WSL2 확인" },
      { eq: "source ~/llm/.venv/bin/activate", why: "가상환경" },
      { eq: "python Chapter00/setup/…/python_environment_check.py", why: "패키지 버전 [OK]" },
      { eq: "python -c 'import torch; print(torch.cuda.is_available())'", why: "GPU 여부" },
      { eq: "jupyter lab → env_check.ipynb 실행", why: "실습 0-1" }] },
  ],
  end: [
    { type: "table", title: "0장 완료 체크리스트", head: ["항목", "확인 방법", "완료"], colW: [3.6, 6.4, 2.3],
      rows: [["WSL2 Ubuntu", "`wsl -l -v`", "☐"], ["uv 가상환경", "`which python`", "☐"], ["패키지", "환경 점검 스크립트 모두 OK", "☐"], ["워크북 저장소", "`ls ~/llm/llm-from-scratch-workbook`", "☐"], ["내 실습 저장소", "GitHub 에 my-llm-labs", "☐"], ["Colab", "T4 GPU 노트북 실행", "☐"]] },
  ],
};
