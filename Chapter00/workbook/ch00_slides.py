# 0장 실습 환경 구성 — 슬라이드 코드 실행 스크립트 (tools/docs/gen.js 로 생성, 직접 수정 금지)
# 슬라이드와 같은 순서로 실행합니다. 장 폴더의 실습 준비 슬라이드대로 파일을 복사한 작업 폴더에서 실행하세요.
# 빈칸 채우기 슬라이드는 주석으로만 넣었습니다 (workbook/ch00-워크시트.md 참고).

# %% C-1. Colab 첫 셀 템플릿
# (Colab 전용 셀)
# # 1) 필요한 패키지 설치 (Colab에는 torch, numpy, pandas, matplotlib, tensorflow 기본 설치)
# !pip -q install tiktoken
# 
# # 2) 구글 드라이브 연결 → 결과 영구 보존
# from google.colab import drive
# drive.mount('/content/drive')
# 
# import os
# WORK = "/content/drive/MyDrive/llm-labs"
# os.makedirs(WORK, exist_ok=True)
# os.chdir(WORK)                      # 이후 저장되는 파일은 드라이브에 남음
# print("작업 폴더:", os.getcwd())
# 
# # 3) 장치 확인
# import torch
# print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available())
# if torch.cuda.is_available():
#     print(torch.cuda.get_device_name(0))   # 예: Tesla T4

# %% 실습 0-1 참고 코드: CPU vs GPU 행렬곱
import time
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
    print(f"GPU : {bench('cuda')*1000:.2f} ms")
