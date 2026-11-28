module.exports = {
  title: "부록 E LoRA를 사용한 파라미터 효율적인 미세 튜닝", short: "부록 E LoRA 미세 튜닝",
  slides: [
    { type: "cover", kicker: "APPENDIX E · 실습 워크북", title: "LoRA로 하는\n파라미터 효율적 미세 튜닝", subtitle: "사전 훈련 가중치는 얼리고 작은 저랭크 행렬만 학습하는 LoRA를 직접 구현해 6장 스팸 분류기를 다시 미세 튜닝합니다", meta: "교재: 부록 E (E.1~E.4)  |  노트북: 080421/appendix-E/01_main-chapter-code/appendix-E.ipynb  |  소요: 3시간  |  선수: 6장", chips: ["PEFT", "저랭크 분해", "LoRALayer", "rank·alpha", "가중치 병합"], hi: 2 },
    { type: "cards", title: "학습 목표", tag: { text: "목표", kind: "concept" }, cards: [
      { h: "LoRA 원리", t: "가중치 변화 ΔW를 두 작은 행렬 **A·B의 곱**으로 근사하는 아이디어를 설명한다" },
      { h: "직접 구현", t: "`LoRALayer`, `LinearWithLoRA`, `replace_linear_with_lora` 를 구현한다" },
      { h: "적용과 비교", t: "GPT-2의 모든 Linear 층에 LoRA를 적용해 학습 파라미터를 **약 2%** 로 줄인다" },
      { h: "실전 감각", t: "rank·alpha의 영향, 가중치 병합, 실무 PEFT 라이브러리와의 관계를 이해한다" },
    ] },

    { type: "section", num: "1", title: "LoRA 소개", desc: "E.1절 · 저랭크 적응(Low-Rank Adaptation)의 아이디어" },
    { type: "bullets", title: "E.1 전체 미세 튜닝의 문제와 LoRA", lead: "전체 미세 튜닝은 모든 가중치 W를 W + ΔW로 갱신합니다. ΔW는 W와 같은 크기라 **메모리·저장 공간이 모델만큼** 필요합니다.", bullets: [
      "관찰: 미세 튜닝으로 생기는 ΔW는 **낮은 랭크(rank)** 로 잘 근사됨",
      "LoRA: `ΔW ≈ A @ B`, A는 (in × r), B는 (r × out), r은 작은 수(예: 8, 16)",
      "원래 W는 **동결**, A와 B만 학습",
      "순전파: `x @ W + α · (x @ A @ B)` → 원래 출력에 작은 보정을 더함",
      "B를 0으로 초기화 → 훈련 시작 시점에는 원래 모델과 **완전히 같은 출력**",
      "작업마다 A·B(수 MB)만 저장해 하나의 기반 모델에 여러 작업을 바꿔 끼울 수 있음",
    ], side: { title: "크기 비교 (768×768 층)", big: "98%↓", text: ["전체 ΔW: 768 × 768 = 589,824", "LoRA r=16: 768×16 + 16×768 = 24,576", "약 **4.2%** 의 파라미터로 같은 모양의 보정"] } },
    { type: "shapes", title: "LoRA 순전파의 텐서 크기", lead: "Linear(768 → 3072) 층, 입력 (b, T, 768), rank r = 16 예시", flow: [
      { op: "입력 x", shape: "(b, T, 768)" },
      { op: "원래 Linear (동결)", shape: "x @ Wᵀ\n→ (b, T, 3072)" },
      { op: "x @ A", shape: "A: (768, 16)\n→ (b, T, 16)" },
      { op: "@ B · α", shape: "B: (16, 3072)\n→ (b, T, 3072)" },
      { op: "더하기", shape: "(b, T, 3072)" },
    ], points: [
      "중간 차원이 r=16으로 **병목(bottleneck)** 을 만듭니다",
      "A는 카이밍 균등 분포로 초기화, B는 0 → 초기 보정값 = 0",
      "α(alpha)는 보정의 크기를 조절하는 배율 (이 구현은 `alpha × (x@A@B)`)",
      "원 논문·PEFT 라이브러리는 보통 `alpha / r` 로 스케일링 → 실습 E-2에서 차이 확인",
    ] },

    { type: "section", num: "2", title: "데이터셋과 모델 준비", desc: "E.2 ~ E.3절 · 6장과 동일한 스팸 데이터와 GPT-2 124M" },
    { type: "code", title: "E.2 데이터셋 준비 (6장과 동일)", file: "appendix-E.ipynb", code:
`import urllib
from pathlib import Path
import pandas as pd
import torch
import tiktoken
from torch.utils.data import DataLoader
from previous_chapters import (download_and_unzip_spam_data, create_balanced_dataset,
                               random_split, SpamDataset)

url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
zip_path = "sms_spam_collection.zip"
extracted_path = "sms_spam_collection"
data_file_path = Path(extracted_path) / "SMSSpamCollection.tsv"
try:
    download_and_unzip_spam_data(url, zip_path, extracted_path, data_file_path)
except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
    print(f"Primary URL failed: {e}. Trying backup URL...")
    url = "https://f001.backblazeb2.com/file/LLMs-from-scratch/sms%2Bspam%2Bcollection.zip"
    download_and_unzip_spam_data(url, zip_path, extracted_path, data_file_path)

df = pd.read_csv(data_file_path, sep="\\t", header=None, names=["Label", "Text"])
balanced_df = create_balanced_dataset(df)
balanced_df["Label"] = balanced_df["Label"].map({"ham": 0, "spam": 1})
train_df, validation_df, test_df = random_split(balanced_df, 0.7, 0.1)
train_df.to_csv("train.csv", index=None)
validation_df.to_csv("validation.csv", index=None)
test_df.to_csv("test.csv", index=None)

tokenizer = tiktoken.get_encoding("gpt2")
train_dataset = SpamDataset("train.csv", max_length=None, tokenizer=tokenizer)
val_dataset = SpamDataset("validation.csv", max_length=train_dataset.max_length, tokenizer=tokenizer)
test_dataset = SpamDataset("test.csv", max_length=train_dataset.max_length, tokenizer=tokenizer)

torch.manual_seed(123)
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=8, num_workers=0, drop_last=False)
test_loader = DataLoader(test_dataset, batch_size=8, num_workers=0, drop_last=False)
print(f"{len(train_loader)} training batches")    # 130
print(f"{len(val_loader)} validation batches")    # 19
print(f"{len(test_loader)} test batches")         # 38`, points: [
      "부록 E 폴더의 `previous_chapters.py` 에 6장 함수(다운로드, 균형, 분할, SpamDataset 등)가 모두 포함",
      "6장 실습 폴더의 `sms_spam_collection/` 을 복사해 두면 다운로드를 건너뜀",
      "배치 수가 130 / 19 / 38 이면 6장과 같은 데이터",
    ] },
    { type: "code", title: "E.3 모델 초기화와 분류 헤드", file: "appendix-E.ipynb", code:
`import torch._dynamo   # TensorFlow 보다 먼저 로드 (최신 버전 조합의 LLVM 충돌 방지, 0장 트러블슈팅 참고)
from gpt_download import download_and_load_gpt2
from previous_chapters import GPTModel, load_weights_into_gpt, calc_accuracy_loader

CHOOSE_MODEL = "gpt2-small (124M)"
BASE_CONFIG = {
    "vocab_size": 50257,     # Vocabulary size
    "context_length": 1024,  # Context length
    "drop_rate": 0.0,        # Dropout rate
    "qkv_bias": True         # Query-key-value bias
}
model_configs = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
}
BASE_CONFIG.update(model_configs[CHOOSE_MODEL])

settings, params = download_and_load_gpt2(model_size="124M", models_dir="gpt2")
model = GPTModel(BASE_CONFIG)
load_weights_into_gpt(model, params)
model.eval()

torch.manual_seed(123)
num_classes = 2
model.out_head = torch.nn.Linear(in_features=768, out_features=num_classes)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

torch.manual_seed(123)
train_accuracy = calc_accuracy_loader(train_loader, model, device, num_batches=10)
val_accuracy = calc_accuracy_loader(val_loader, model, device, num_batches=10)
test_accuracy = calc_accuracy_loader(test_loader, model, device, num_batches=10)
print(f"Training accuracy: {train_accuracy*100:.2f}%")    # 46.25%
print(f"Validation accuracy: {val_accuracy*100:.2f}%")    # 45.00%
print(f"Test accuracy: {test_accuracy*100:.2f}%")         # 48.75%`, points: [
      "6장과 달리 **마지막 블록을 풀지 않음** → 대신 모든 Linear 층에 LoRA",
      "분류 헤드도 LoRA로 감싸지고, 원래 헤드 가중치는 무작위 초기값 그대로 동결됨 (뒤의 토론 슬라이드)",
      "미세 튜닝 전 정확도 약 50% = 찍기 수준",
    ] },

    { type: "section", num: "3", title: "LoRA 구현과 미세 튜닝", desc: "E.4절 · LoRALayer, LinearWithLoRA, 층 교체, 훈련" },
    { type: "code", title: "E.4 LoRALayer와 LinearWithLoRA", file: "appendix-E.ipynb", code:
`import math

class LoRALayer(torch.nn.Module):
    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        self.A = torch.nn.Parameter(torch.empty(in_dim, rank))
        torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))  # similar to standard weight initialization
        self.B = torch.nn.Parameter(torch.zeros(rank, out_dim))
        self.alpha = alpha

    def forward(self, x):
        x = self.alpha * (x @ self.A @ self.B)
        return x


class LinearWithLoRA(torch.nn.Module):
    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(
            linear.in_features, linear.out_features, rank, alpha
        )

    def forward(self, x):
        return self.linear(x) + self.lora(x)`, points: [
      "`LoRALayer`: A (in×r), B (r×out) 두 파라미터만 가짐",
      "`kaiming_uniform_(a=√5)`: `nn.Linear` 기본 초기화와 같은 방식",
      "**B = 0** → 처음에는 LoRA 출력이 0",
      "`LinearWithLoRA`: 기존 Linear를 감싸 원래 출력 + LoRA 출력",
      "기존 Linear 객체를 그대로 보관하므로 사전 훈련 가중치 유지",
    ] },
    { type: "codeout", title: "E.4 모든 Linear 층 교체와 파라미터 수", file: "appendix-E.ipynb", code:
`def replace_linear_with_lora(model, rank, alpha):
    for name, module in model.named_children():
        if isinstance(module, torch.nn.Linear):
            # Replace the Linear layer with LinearWithLoRA
            setattr(model, name, LinearWithLoRA(module, rank, alpha))
        else:
            # Recursively apply the same function to child modules
            replace_linear_with_lora(module, rank, alpha)

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total trainable parameters before: {total_params:,}")

for param in model.parameters():
    param.requires_grad = False
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total trainable parameters after: {total_params:,}")

replace_linear_with_lora(model, rank=16, alpha=16)
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total trainable LoRA parameters: {total_params:,}")`, out:
`Total trainable parameters before:
  124,441,346

Total trainable parameters after:
  0

Total trainable LoRA parameters:
  2,666,528   (약 2.1%)

print(model) 일부:
 (W_query): LinearWithLoRA(
   (linear): Linear(768, 768, bias=True)
   (lora): LoRALayer() )
 (ff.layers.0): LinearWithLoRA(
   (linear): Linear(768, 3072) ...`, split: 7.2, check: "`named_children` 으로 하위 모듈을 **재귀적으로** 탐색하며 `nn.Linear` 를 찾아 `setattr` 로 교체합니다. 순서가 중요합니다: **먼저 전체 동결 → 그다음 LoRA 추가** (새로 만든 A·B만 학습 가능)." },
    { type: "table", title: "E.4 LoRA 파라미터 2,666,528개 검산", lead: "rank r = 16, LoRA 파라미터 = in × r + r × out", head: ["층", "in → out", "층당 LoRA 파라미터", "개수", "합계"], colW: [3.0, 2.3, 2.6, 1.6, 2.6], rows: [
      ["W_query, W_key, W_value, out_proj", "768 → 768", "24,576", "4 × 12", "1,179,648"],
      ["ff.layers[0]", "768 → 3072", "61,440", "12", "737,280"],
      ["ff.layers[2]", "3072 → 768", "61,440", "12", "737,280"],
      ["out_head (분류 헤드)", "768 → 2", "12,320", "1", "12,320"],
      ["**합계**", "", "", "", "**2,666,528**"],
    ], note: "6장 방식(마지막 블록 + final_norm + 헤드)의 학습 파라미터 약 709만 개보다도 적습니다." },
    { type: "codeout", title: "E.4 LoRA 미세 튜닝 실행", file: "appendix-E.ipynb", code:
`import time
from previous_chapters import train_classifier_simple

start_time = time.time()
torch.manual_seed(123)
optimizer = torch.optim.AdamW(model.parameters(),
                              lr=5e-5, weight_decay=0.1)
num_epochs = 5
train_losses, val_losses, train_accs, val_accs, \\
    examples_seen = train_classifier_simple(
        model, train_loader, val_loader, optimizer,
        device, num_epochs=num_epochs,
        eval_freq=50, eval_iter=5)

end_time = time.time()
print(f"Training completed in "
      f"{(end_time - start_time) / 60:.2f} minutes.")

# 전체 데이터 정확도
train_accuracy = calc_accuracy_loader(train_loader, model, device)
val_accuracy = calc_accuracy_loader(val_loader, model, device)
test_accuracy = calc_accuracy_loader(test_loader, model, device)
print(f"Training accuracy: {train_accuracy*100:.2f}%")
print(f"Validation accuracy: {val_accuracy*100:.2f}%")
print(f"Test accuracy: {test_accuracy*100:.2f}%")`, out:
`Ep 1 (Step 000100): Train 0.111, Val 0.229
Training accuracy: 97.50% | Validation: 95.00%
Ep 2 (Step 000200): Train 0.008, Val 0.052
...
Ep 5 (Step 000600): Train 0.000, Val 0.056
Training accuracy: 100.00% | Validation: 97.50%
Training completed in 12.10 minutes. (CPU)

최종:
Training accuracy: 100.00%
Validation accuracy: 96.64%
Test accuracy: 97.33%   ← 6장 95.67%`, split: 6.6, check: "학습 파라미터는 더 적지만 테스트 정확도는 6장보다 약간 높습니다. 다만 LoRA는 **모든 층**에 추가 연산이 붙어 순전파가 조금 느려질 수 있습니다(위 시간은 CPU 기준 예시)." },
    { type: "bullets", title: "토론: 분류 헤드는 왜 학습이 될까", lead: "출력층을 새로 만들고 바로 전체 동결했으므로 `out_head.linear` 의 가중치는 **무작위 초기값 그대로** 고정됩니다.", bullets: [
      "그런데도 동작하는 이유: `out_head` 도 Linear라서 LoRA로 감싸졌고, 그 A·B(12,320개)가 학습됨",
      "결국 헤드 출력 = 무작위 고정 투영 + 학습된 저랭크 보정",
      "실무 대안 1: 헤드는 LoRA 없이 **전체 학습** (`requires_grad=True`) — PEFT 라이브러리의 `modules_to_save` 개념",
      "실무 대안 2: 어텐션 층(W_q, W_v)에만 LoRA를 적용해 파라미터를 더 줄임 (원 논문 설정)",
      "실습 E-3에서 이 설정들을 비교합니다",
    ], side: { title: "PEFT 라이브러리 (참고)", dark: true, text: ["Hugging Face `peft` 패키지의 `LoraConfig(r, lora_alpha, target_modules, ...)` 로 같은 일을 몇 줄로 처리", "직접 구현을 이해하면 설정값의 의미가 분명해집니다"] } },
    { type: "lab", id: "E-1", title: "LoRA 가중치 병합(merge) 구현", goal: "훈련된 LoRA를 원래 가중치에 합쳐 추론 시 추가 연산을 없애고 결과가 같음을 검증한다",
      steps: ["`LinearWithLoRA` 에 `merge()` 메서드 추가: `linear.weight += (alpha * A @ B).T` (torch.no_grad 안에서)", "`replace_lora_with_merged_linear(model)` 작성: 모든 LinearWithLoRA를 병합된 `nn.Linear` 로 되돌림", "병합 전후 같은 입력 배치의 로짓을 `torch.allclose(atol=1e-5)` 로 비교", "병합 전후 테스트 정확도와 추론 시간 비교", "병합 모델 state_dict 크기 vs LoRA 파라미터만 저장한 크기 비교 (`{k: v for k, v in sd.items() if 'lora' in k}`)"],
      check: ["병합 전후 출력 일치", "추론 시간 감소 확인", "LoRA만 저장 시 수 MB 수준"],
      submit: "merge 코드 + 비교 표",
      answer: "nn.Linear는 y = x W^T + b 이므로 LoRA 보정 alpha*(x@A@B) 를 반영하려면 W += (alpha*A@B).T. LoRA 파라미터 2.67M × 4바이트 ≈ 10.7MB, 전체 모델은 수백 MB. 작업별 어댑터만 배포 가능." },
    { type: "lab", id: "E-2", title: "rank와 alpha 하이퍼파라미터 탐색", goal: "LoRA의 핵심 하이퍼파라미터가 정확도와 학습 파라미터 수에 미치는 영향을 측정한다",
      steps: ["매 실험마다 GPT-2를 새로 로드하는 함수 `run_lora(rank, alpha, epochs=3)` 작성", "rank ∈ {1, 4, 16, 64} (alpha = rank로 고정) → 학습 파라미터 수, 테스트 정확도, 시간 기록", "rank=16 고정, alpha ∈ {1, 8, 16, 32} 실험", "`alpha / rank` 스케일링 버전 `LoRALayer` 를 만들어 rank를 바꿔도 alpha를 다시 맞출 필요가 줄어드는지 확인", "결과를 표와 꺾은선 그래프로 정리"],
      check: ["rank별·alpha별 결과 표", "rank 1에서도 상당한 정확도가 나오는지 관찰", "alpha 과대 시 훈련 불안정 여부"],
      submit: "결과 표 + 그래프 + 권장 설정",
      answer: "이 작업은 쉬워서 rank 1~4로도 90%대가 나오는 경우가 많음. alpha가 너무 크면 초기 업데이트가 커져 손실이 튈 수 있음. alpha/rank 스케일링은 rank 변경 시 유효 학습률을 일정하게 유지하는 효과." },
    { type: "lab", id: "E-3", title: "적용 위치 비교: 어디에 LoRA를 붙일까", goal: "LoRA 적용 층 선택과 헤드 처리 방식에 따른 효율·성능을 비교한다",
      steps: ["설정 A: 모든 Linear (교재)", "설정 B: 어텐션 W_query, W_value 에만 LoRA (이름으로 필터링하는 `replace_linear_with_lora` 변형 작성)", "설정 C: 설정 A + 분류 헤드는 LoRA 없이 전체 학습", "설정 D: 6장 방식 (LoRA 없이 마지막 블록 + 헤드)", "각 설정의 학습 파라미터 수, 3 에포크 후 테스트 정확도, 훈련 시간을 표로 비교", "(도전) 7장 지시 미세 튜닝에 LoRA(설정 B)를 적용해 GPU 메모리 사용량 비교"],
      check: ["4개 설정 비교표", "파라미터 효율 vs 정확도 해석", "(도전) 7장 메모리 비교"],
      submit: "비교 보고서",
      answer: "B는 파라미터가 가장 적음(12층×2×24,576 = 589,824 + 헤드 처리). C는 헤드를 직접 학습해 수렴이 빠를 수 있음. 7장에 LoRA 적용 시 옵티마이저 상태가 LoRA 파라미터에만 생겨 GPU 메모리가 크게 줄어듦." },
    { type: "trouble", rows: [
      ["학습 파라미터가 0", "LoRA 추가 **전에** 동결을 안 했거나, 추가 **후에** 전체 동결", "순서: 전체 동결 → replace_linear_with_lora"],
      ["`RecursionError` / 이미 감싼 층을 또 감쌈", "replace 함수를 두 번 호출", "모델을 새로 로드 후 한 번만 호출"],
      ["정확도가 오르지 않음", "B 초기화를 0이 아닌 값으로 바꿈, lr 너무 작음", "B=0 유지, lr 5e-5~1e-4"],
      ["`load_state_dict` 키 불일치", "LoRA 적용 전/후 구조 차이 (`linear.` 접두사)", "같은 구조(LoRA 적용 후)를 만든 뒤 로드"],
      ["LoRA 적용 후 추론이 느림", "모든 층에 추가 행렬 곱", "실습 E-1 병합 후 배포"],
    ] },
    { type: "quiz", qs: [
      { q: "LoRA에서 B를 0으로 초기화하는 이유는?", a: "훈련 시작 시 LoRA 출력이 0이 되어 사전 훈련 모델과 완전히 같은 동작에서 출발하기 위해" },
      { q: "768×768 Linear에 r=8 LoRA를 붙이면 학습 파라미터 수는?", a: "768×8 + 8×768 = 12,288" },
      { q: "동결과 LoRA 추가의 올바른 순서는?", a: "먼저 모든 파라미터 동결 → 그다음 LoRA 층 추가 (새 A·B만 requires_grad=True)" },
      { q: "LoRA 가중치를 병합할 때 전치가 필요한 이유는?", a: "nn.Linear 가중치는 (out, in) 형태이고 A@B는 (in, out) 형태이기 때문" },
      { q: "LoRA의 저장·배포상의 이점은?", a: "작업별로 수 MB의 A·B만 저장해 하나의 기반 모델에 교체하며 사용 가능" },
      { q: "이 부록의 LoRA 분류기가 6장보다 정확도가 비슷하거나 높은데도 실무에서 고려할 단점은?", a: "모든 층에 추가 연산이 붙어 병합 전 추론이 느려지고, 적용 위치·rank·alpha 하이퍼파라미터 튜닝이 필요" },
    ] },
    { type: "summary", items: [
      "LoRA: ΔW ≈ A·B (저랭크), 원래 W는 동결",
      "LoRALayer(A: in×r, B: r×out, B=0 초기화) + LinearWithLoRA",
      "replace_linear_with_lora로 모든 Linear를 재귀적으로 교체",
      "학습 파라미터 124M → 2.67M (약 2%)",
      "스팸 분류 테스트 정확도 약 97.3% (6장 95.7%)",
      "병합(merge)으로 추론 오버헤드 제거, 어댑터만 배포 가능",
    ], next: "학기 프로젝트: 7장 지시 미세 튜닝에 LoRA를 적용해 Colab 무료 GPU에서 355M 모델을 튜닝해 보세요." },
    { type: "credits" },
  ],
};
