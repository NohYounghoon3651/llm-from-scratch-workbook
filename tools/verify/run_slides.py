"""슬라이드의 파이썬 코드를 슬라이드 순서대로 한 프로세스에서 실행해 오류를 찾습니다.

사용법 (저장소 루트에서):
    node tools/verify/extract.js
    python tools/verify/run_slides.py ch02            # 한 장
    python tools/verify/run_slides.py ch05 --quick    # 훈련 데이터를 줄여 빠르게
    OFFLINE=1 python tools/verify/run_slides.py ch06  # 인터넷 없이 (가짜 GPT-2 체크포인트·로컬 데이터)

- 빈칸 채우기 슬라이드는 fill_answers.py 의 정답을 넣어 실행하고 결과를 검사합니다.
- 노트북 전용 셸 명령(`!pip`, `!wget`)과 Colab 전용 셀은 건너뜁니다.
- 의도된 오류(2장 KeyError 시연)는 통과로 칩니다.
- 예기치 않은 오류가 하나라도 있으면 종료 코드 1을 돌려줍니다.
"""
import argparse, contextlib, json, os, re, shutil, sys, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CH = {"ch00": "Chapter00", "ch01": "Chapter01", "ch02": "Chapter02", "ch03": "Chapter03", "ch04": "Chapter04",
      "ch05": "Chapter05", "ch06": "Chapter06", "ch07": "Chapter07", "appA": "AppendixA", "appD": "AppendixD", "appE": "AppendixE"}
# 장별로 작업 폴더에 복사할 저장소 파일 (실습 준비 슬라이드와 같은 구성)
FILES = {
    "ch02": ["Chapter02/01_main-chapter-code/the-verdict.txt"],
    "ch04": ["Chapter04/01_main-chapter-code/previous_chapters.py"],
    "ch05": ["Chapter05/01_main-chapter-code/previous_chapters.py", "Chapter05/01_main-chapter-code/gpt_download.py",
             "Chapter02/01_main-chapter-code/the-verdict.txt"],
    "ch06": ["Chapter06/01_main-chapter-code/previous_chapters.py", "Chapter06/01_main-chapter-code/gpt_download.py"],
    "ch07": ["Chapter07/01_main-chapter-code/previous_chapters.py", "Chapter07/01_main-chapter-code/gpt_download.py",
             "Chapter07/01_main-chapter-code/instruction-data.json"],
    "appD": ["AppendixD/01_main-chapter-code/previous_chapters.py", "AppendixD/01_main-chapter-code/the-verdict.txt"],
    "appE": ["AppendixE/01_main-chapter-code/previous_chapters.py", "AppendixE/01_main-chapter-code/gpt_download.py"],
}
# --quick: 코드는 그대로 두고 데이터·모델 크기만 줄이는 주입 코드 (슬라이드 제목 앞에 실행)
QUICK = {
    "ch07": {
        "7.4 데이터 로더 생성": "train_data = train_data[:80]; val_data = val_data[:16]; test_data = test_data[:4]",
        "7.6 미세 튜닝 실행 (2 에포크)": (
            "import gc\nCHOOSE_MODEL = 'gpt2-small (124M)'\nBASE_CONFIG.update(model_configs[CHOOSE_MODEL])\n"
            "del model, params; gc.collect()\n"
            "settings, params = download_and_load_gpt2(model_size='124M', models_dir='gpt2')\n"
            "model = GPTModel(BASE_CONFIG); load_weights_into_gpt(model, params); model.eval(); del params; gc.collect()"),
    },
    "appE": {
        "E.4 LoRA 미세 튜닝 실행": (
            "from torch.utils.data import Subset\n"
            "train_loader = DataLoader(Subset(train_dataset, range(160)), batch_size=8, shuffle=True, num_workers=0, drop_last=True)"),
    },
    "ch06": {
        "6.7 미세 튜닝 실행 (5 에포크)": (
            "from torch.utils.data import Subset\n"
            "train_loader = DataLoader(Subset(train_dataset, range(240)), batch_size=8, shuffle=True, num_workers=0, drop_last=True)"),
    },
}
# 메모리가 적은 환경(7~8GB)에서 5장 저장·로드 슬라이드 전에 훈련 상태를 정리
MEM_SAVE = {"ch05": {"5.4 파이토치로 모델 저장하고 불러오기": "import gc; gc.collect()"}}
EXPECTED_ERRORS = {("ch02", "2.3 인코드와 디코드 실행"): "KeyError"}


def setup_workdir(deck, offline):
    wd = os.path.join(HERE, "work", deck)
    os.makedirs(wd, exist_ok=True)
    for rel in FILES.get(deck, []):
        shutil.copy(os.path.join(ROOT, rel), wd)
    if offline and deck in ("ch05", "ch06", "ch07", "appE"):
        fake = os.path.join(HERE, "work", "fakegpt2")
        if not os.path.isdir(os.path.join(fake, "124M")):
            sys.exit("가짜 체크포인트가 없습니다: python tools/verify/mkckpt.py 124M (7장은 355M도)")
        link = os.path.join(wd, "gpt2")
        if not os.path.exists(link):
            os.symlink(fake, link)
        sms = os.path.join(HERE, "work", "sms.tsv")
        if deck in ("ch06", "appE") and os.path.exists(sms):
            os.makedirs(os.path.join(wd, "sms_spam_collection"), exist_ok=True)
            shutil.copy(sms, os.path.join(wd, "sms_spam_collection", "SMSSpamCollection.tsv"))
    return wd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("deck")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="", help="실행할 슬라이드 제목 일부 (쉼표 구분)")
    args = ap.parse_args()
    offline = os.environ.get("OFFLINE") == "1"

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.show = lambda *a, **k: None

    snips = [s for s in json.load(open(os.path.join(HERE, "build", "snippets.json"), encoding="utf-8"))
             if s["deck"] == args.deck and s["lang"] != "bash"]
    sys.path.insert(0, HERE)
    from fill_answers import filled_code

    wd = setup_workdir(args.deck, offline)
    os.chdir(wd)
    sys.path.insert(0, wd)
    import torch, torch._dynamo  # noqa: F401  (텐서플로보다 먼저: LLVM 충돌 방지)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    if offline:
        try:
            import gpt_download
            gpt_download.download_file = lambda url, destination, backup_url=None: None
        except ImportError:
            pass

    ns = {"__name__": "__main__"}
    inject = dict(MEM_SAVE.get(args.deck, {}))
    if args.quick:
        inject.update(QUICK.get(args.deck, {}))
    only = [x.strip() for x in args.only.split(",") if x.strip()]
    failures = []
    for s in snips:
        title = s["title"]
        if only and not any(o in title for o in only):
            continue
        code = s["code"]
        if s["type"] == "fill":
            code = filled_code(args.deck, code)
        if "google.colab" in code:
            print(f"\n##### [{args.deck}] {title}\n----- SKIP (Colab 전용 셀)")
            continue
        code = "\n".join(("pass  # " + ln.strip()) if ln.strip().startswith("!") else ln for ln in code.split("\n"))
        for key, src in inject.items():
            if title.startswith(key):
                print(f"##### [inject] {src.splitlines()[0]}")
                exec(src, ns)
        print(f"\n##### [{args.deck}] {s['type']} | {title}", flush=True)
        t0 = time.time()
        try:
            exec(compile(code, f"{args.deck}:{title}", "exec"), ns)
            print(f"----- OK ({time.time() - t0:.1f}s)", flush=True)
        except Exception as e:
            exp = EXPECTED_ERRORS.get((args.deck, title))
            if exp and type(e).__name__ == exp:
                print(f"----- OK (의도된 {exp}: {e})", flush=True)
                continue
            print("----- ERROR:", type(e).__name__, str(e)[:500], flush=True)
            for fr in traceback.extract_tb(e.__traceback__)[-3:]:
                print("     at", fr.filename, fr.lineno, (fr.line or "")[:120])
            failures.append(title)
    print("\n===== 결과:", "통과" if not failures else f"실패 {len(failures)}개 → {failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
