"""개인 실습 정답의 수치를 계산으로 확인합니다 (강사용).

사용법 (저장소 루트에서): python tools/verify/lab_checks.py
5장 previous_chapters.py 와 the-verdict.txt 를 work/labs 에 복사해 실행합니다.
"""
import os, runpy, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
wd = os.path.join(HERE, "work", "labs")
os.makedirs(wd, exist_ok=True)
shutil.copy(os.path.join(ROOT, "Chapter05/01_main-chapter-code/previous_chapters.py"), wd)
shutil.copy(os.path.join(ROOT, "Chapter02/01_main-chapter-code/the-verdict.txt"), wd)
os.chdir(wd); sys.path.insert(0, wd)
for f in ("lab_checks_1.py", "lab_checks_2.py"):
    print(f"\n######## {f}")
    runpy.run_path(os.path.join(HERE, f), run_name="__main__")
print("\nLAB CHECKS DONE")
