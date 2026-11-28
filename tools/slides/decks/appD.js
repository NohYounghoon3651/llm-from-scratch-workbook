module.exports = {
  title: "부록 D 훈련 루프에 부가 기능 추가하기", short: "부록 D 훈련 루프 개선",
  slides: [
    { type: "cover", kicker: "APPENDIX D · 실습 워크북", title: "훈련 루프에\n부가 기능 추가하기", subtitle: "학습률 웜업, 코사인 감쇠, 그레이디언트 클리핑으로 5장의 훈련 루프를 실전 LLM 훈련에 가깝게 개선합니다", meta: "교재: 부록 D (D.1~D.4)  |  노트북: 080421/appendix-D/01_main-chapter-code/appendix-D.ipynb  |  소요: 3시간  |  선수: 5장", chips: ["웜업", "코사인 감쇠", "클리핑", "train_model", "스케줄러"], hi: 0 },
    { type: "cards", title: "학습 목표", tag: { text: "목표", kind: "concept" }, cards: [
      { h: "학습률 웜업", t: "초기 몇 스텝 동안 학습률을 선형으로 올리는 이유와 구현을 이해한다" },
      { h: "코사인 감쇠", t: "웜업 이후 학습률을 코사인 곡선으로 줄여 안정적으로 수렴시킨다" },
      { h: "그레이디언트 클리핑", t: "그레이디언트 노름을 1.0 이하로 제한해 폭주를 막는다" },
      { h: "통합", t: "세 기법을 합친 `train_model` 함수로 GPT를 훈련하고 5장 결과와 비교한다" },
    ] },
    { type: "stack", title: "학습률 스케줄 전체 모양", sideTitle: "왜 학습률을 바꿀까", layers: [
      { name: "① 웜업: initial_lr → peak_lr 선형 증가", shape: "처음 20% 스텝" },
      { name: "② 정점: peak_lr", shape: "웜업 끝" },
      { name: "③ 코사인 감쇠: peak_lr → min_lr", shape: "나머지 80%", dark: true },
      { name: "④ 그레이디언트 클리핑 (웜업 이후 매 스텝)", shape: "max_norm=1.0", hi: true },
    ], points: [
      "훈련 초기 가중치는 무작위 → 큰 학습률이면 **크게 튀어** 발산 위험 → 웜업",
      "후반에는 최적점 근처 → 작은 학습률로 **미세 조정** → 감쇠",
      "드물게 생기는 큰 그레이디언트가 학습을 망치지 않게 → 클리핑",
      "GPT-3, Llama 등 대부분의 LLM 사전 훈련에서 표준적으로 사용",
    ] },
    { type: "code", title: "실습 준비: 모델과 데이터 (5장과 동일)", file: "appendix-D.ipynb", code:
`import torch
from previous_chapters import GPTModel, create_dataloader_v1
# 또는: from llms_from_scratch.ch04 import GPTModel  (pip install llms-from-scratch)

GPT_CONFIG_124M = {
    "vocab_size": 50257, "context_length": 256, "emb_dim": 768,
    "n_heads": 12, "n_layers": 12, "drop_rate": 0.1, "qkv_bias": False
}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
model.eval()

import os, urllib.request
file_path = "the-verdict.txt"
url = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch02/01_main-chapter-code/the-verdict.txt"
if not os.path.exists(file_path):
    with urllib.request.urlopen(url) as response:
        text_data = response.read().decode('utf-8')
    with open(file_path, "w", encoding="utf-8") as file:
        file.write(text_data)
else:
    with open(file_path, "r", encoding="utf-8") as file:
        text_data = file.read()

train_ratio = 0.90
split_idx = int(train_ratio * len(text_data))
torch.manual_seed(123)
train_loader = create_dataloader_v1(text_data[:split_idx], batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"], drop_last=True, shuffle=True, num_workers=0)
val_loader = create_dataloader_v1(text_data[split_idx:], batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"], drop_last=False, shuffle=False, num_workers=0)`, points: [
      "저장소 `appendix-D/01_main-chapter-code/` 에 `previous_chapters.py`, `the-verdict.txt` 포함",
      "훈련 배치 9개 → 15 에포크면 총 135 스텝",
      "주석의 `llms_from_scratch` 는 원저자가 배포하는 PyPI 패키지 (선택)",
    ] },

    { type: "section", num: "1", title: "학습률 웜업과 코사인 감쇠", desc: "D.1 ~ D.2절 · 스텝마다 학습률을 직접 계산해 옵티마이저에 적용" },
    { type: "codeout", title: "D.1 학습률 웜업", file: "appendix-D.ipynb", code:
`n_epochs = 15
initial_lr = 0.0001
peak_lr = 0.01

total_steps = len(train_loader) * n_epochs
warmup_steps = int(0.2 * total_steps)   # 20% warmup
print(warmup_steps)

lr_increment = (peak_lr - initial_lr) / warmup_steps
global_step = -1
track_lrs = []
optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.1)

for epoch in range(n_epochs):
    for input_batch, target_batch in train_loader:
        optimizer.zero_grad()
        global_step += 1
        if global_step < warmup_steps:
            lr = initial_lr + global_step * lr_increment
        else:
            lr = peak_lr
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
        track_lrs.append(optimizer.param_groups[0]["lr"])
        # 손실 계산과 가중치 갱신 (생략)

import matplotlib.pyplot as plt
total_training_steps = len(train_loader) * n_epochs
plt.figure(figsize=(5, 3))
plt.ylabel("Learning rate"); plt.xlabel("Step")
plt.plot(range(total_training_steps), track_lrs)
plt.tight_layout(); plt.show()`, out:
`27

[그래프]
학습률
0.010 ┤      ┌──────────────
      │     /
      │    /
      │   /
0.000 ┼──/───────────────────
      0  27              135 스텝`, split: 7.4, check: "옵티마이저의 학습률은 `optimizer.param_groups[i][\"lr\"]` 에 저장됩니다. 매 스텝 이 값을 직접 바꾸면 어떤 스케줄이든 구현할 수 있습니다." },
    { type: "codeout", title: "D.2 코사인 감쇠", file: "appendix-D.ipynb", code:
`import math
min_lr = 0.1 * initial_lr
track_lrs = []
lr_increment = (peak_lr - initial_lr) / warmup_steps
global_step = -1

for epoch in range(n_epochs):
    for input_batch, target_batch in train_loader:
        optimizer.zero_grad()
        global_step += 1
        if global_step < warmup_steps:
            # Linear warmup
            lr = initial_lr + global_step * lr_increment
        else:
            # Cosine annealing after warmup
            progress = ((global_step - warmup_steps) /
                        (total_training_steps - warmup_steps))
            lr = min_lr + (peak_lr - min_lr) * 0.5 * (
                1 + math.cos(math.pi * progress))
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
        track_lrs.append(optimizer.param_groups[0]["lr"])

plt.figure(figsize=(5, 3))
plt.ylabel("Learning rate"); plt.xlabel("Step")
plt.plot(range(total_training_steps), track_lrs)
plt.tight_layout(); plt.show()`, out:
`[그래프]
학습률
0.010 ┤      ╭──╮
      │     /    ╲
      │    /      ╲
      │   /        ╲
      │  /          ╲___
0.000 ┼─/──────────────── min_lr
      0  27              135 스텝

progress: 0 → 1
cos(0)=1 → lr = peak_lr
cos(π)=-1 → lr = min_lr`, split: 7.0, check: "`0.5 × (1 + cos(π·progress))` 는 progress가 0→1로 갈 때 **1→0으로 부드럽게** 줄어드는 곡선입니다. 선형 감쇠보다 초반은 천천히, 중반은 빠르게, 끝은 다시 천천히 줄어듭니다." },
    { type: "lab", id: "D-1", title: "스케줄 함수로 분리하고 PyTorch 스케줄러와 비교", goal: "학습률 스케줄을 순수 함수로 만들고 PyTorch 내장 `LambdaLR` 로 같은 결과를 재현한다",
      steps: ["`def lr_at(step, total, warmup, initial, peak, min_lr)` 를 작성 (훈련 루프 없이 학습률만 반환)", "0~134 스텝 학습률을 그래프로 그려 슬라이드 모양과 비교", "`torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda s: lr_at(...)/peak)` 로 같은 스케줄 구현 (옵티마이저 lr=peak)", "두 방식의 학습률 리스트가 `np.allclose` 로 같은지 확인", "웜업 비율을 5%, 20%, 40%로 바꾼 곡선 3개를 한 그래프에 그리기"],
      check: ["직접 구현과 LambdaLR 결과 일치", "웜업 비율별 곡선 비교 그림", "`scheduler.step()` 호출 위치(optimizer.step 이후) 설명"],
      submit: "함수 코드 + 그래프 2장",
      answer: "LambdaLR은 기본 lr에 곱하는 배율을 반환해야 하므로 lr_at(...)/peak_lr. 호출 순서: optimizer.step() 다음 scheduler.step(). 초기 상태(step 0)의 lr도 lambda(0)이 적용됨에 유의." },

    { type: "section", num: "2", title: "그레이디언트 클리핑", desc: "D.3절 · 그레이디언트 노름을 제한해 폭주 방지" },
    { type: "codeout", title: "D.3 클리핑 전후 최대 그레이디언트", file: "appendix-D.ipynb", code:
`from previous_chapters import calc_loss_batch

torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
model.to(device)
loss = calc_loss_batch(input_batch, target_batch, model, device)
loss.backward()

def find_highest_gradient(model):
    max_grad = None
    for param in model.parameters():
        if param.grad is not None:
            grad_values = param.grad.data.flatten()
            max_grad_param = grad_values.max()
            if max_grad is None or max_grad_param > max_grad:
                max_grad = max_grad_param
    return max_grad

print(find_highest_gradient(model))
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
print(find_highest_gradient(model))`, out:
`클리핑 전:
tensor(0.0411)

클리핑 후:
tensor(0.0185)

→ 전체 그레이디언트 벡터의
  L2 노름이 1.0이 되도록
  모든 그레이디언트를 같은
  비율로 축소`, split: 7.6, check: "`clip_grad_norm_` 은 개별 값을 자르는 것이 아니라, **모든 파라미터 그레이디언트를 하나의 긴 벡터로 보고 그 노름**이 max_norm을 넘으면 전체를 같은 비율로 줄입니다. 방향은 유지됩니다." },
    { type: "bullets", title: "그레이디언트 노름 클리핑의 원리", lead: "전체 그레이디언트 벡터 g의 L2 노름이 max_norm보다 크면 g를 `g × (max_norm / ‖g‖)` 로 축소합니다.", bullets: [
      "예: 그레이디언트 행렬 `[[1, 2], [2, 4]]` 의 노름 = √(1+4+4+16) = √25 = **5**",
      "max_norm = 1이면 모든 원소를 5로 나눔 → `[[0.2, 0.4], [0.4, 0.8]]`",
      "노름이 이미 1보다 작으면 아무것도 하지 않음",
      "업데이트 **방향은 그대로**, 크기만 제한 → 한 번의 이상한 배치가 가중치를 망가뜨리지 않음",
      "`clip_grad_value_` 는 개별 값을 자르는 다른 방법 (방향이 바뀔 수 있음)",
      "호출 위치: `loss.backward()` **다음**, `optimizer.step()` **이전**",
    ], side: { title: "LLM에서 특히 중요한 이유", dark: true, text: ["깊은 트랜스포머 + 큰 학습률 + 긴 시퀀스 → 드물게 손실 스파이크 발생", "클리핑이 없으면 스파이크 한 번에 훈련이 발산(nan)할 수 있음"] } },

    { type: "section", num: "3", title: "수정된 훈련 함수", desc: "D.4절 · 웜업 + 코사인 감쇠 + 클리핑을 통합한 train_model" },
    { type: "code", title: "D.4 train_model 함수", file: "appendix-D.ipynb", code:
`import math
from previous_chapters import evaluate_model, generate_and_print_sample

ORIG_BOOK_VERSION = False

def train_model(model, train_loader, val_loader, optimizer, device,
                n_epochs, eval_freq, eval_iter, start_context, tokenizer,
                warmup_steps, initial_lr=3e-05, min_lr=1e-6):
    train_losses, val_losses, track_tokens_seen, track_lrs = [], [], [], []
    tokens_seen, global_step = 0, -1
    peak_lr = optimizer.param_groups[0]["lr"]          # 옵티마이저의 최대 학습률
    total_training_steps = len(train_loader) * n_epochs
    lr_increment = (peak_lr - initial_lr) / warmup_steps

    for epoch in range(n_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            global_step += 1
            if global_step < warmup_steps:              # Linear warmup
                lr = initial_lr + global_step * lr_increment
            else:                                       # Cosine annealing after warmup
                progress = ((global_step - warmup_steps) / (total_training_steps - warmup_steps))
                lr = min_lr + (peak_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr
            track_lrs.append(lr)

            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()

            # 웜업 이후 그레이디언트 클리핑
            if ORIG_BOOK_VERSION:
                if global_step > warmup_steps:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            else:
                if global_step >= warmup_steps:  # 책 원본(>)은 웜업 직후 한 스텝을 건너뜀
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            tokens_seen += input_batch.numel()
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss); val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch+1} (Iter {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")
        generate_and_print_sample(model, tokenizer, device, start_context)
    return train_losses, val_losses, track_tokens_seen, track_lrs`, points: [
      "5장 `train_model_simple` 에 **학습률 계산 블록**과 **클리핑 한 줄**이 추가된 구조",
      "`peak_lr` 은 옵티마이저 생성 시 지정한 lr에서 읽음",
      "`ORIG_BOOK_VERSION`: 책 원본의 `>` 조건은 웜업 직후 한 스텝 클리핑이 빠지는 사소한 버그 → 저장소에서 `>=` 로 수정",
      "학습률 기록 `track_lrs` 를 함께 반환",
    ], points2: [
      "클리핑은 backward와 step 사이",
      "평가·샘플 생성은 5장과 동일",
      "저장소 코드는 출판 후 수정 사항이 반영되어 있으니 책과 다르면 저장소 기준으로",
    ] },
    { type: "codeout", title: "D.4 개선된 훈련 실행 (15 에포크)", file: "appendix-D.ipynb", code:
`import tiktoken
torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
model.to(device)

peak_lr = 0.001  # 책에서는 실수로 5e-4로 설정
optimizer = torch.optim.AdamW(model.parameters(),
    lr=peak_lr, weight_decay=0.1)
tokenizer = tiktoken.get_encoding("gpt2")

n_epochs = 15
train_losses, val_losses, tokens_seen, lrs = \\
    train_model(model, train_loader, val_loader,
        optimizer, device, n_epochs=n_epochs,
        eval_freq=5, eval_iter=1,
        start_context="Every effort moves you",
        tokenizer=tokenizer,
        warmup_steps=warmup_steps,
        initial_lr=1e-5, min_lr=1e-5)`, out:
`Ep 1 (Iter 000000): Train 10.934, Val 10.939
Ep 1 (Iter 000005): Train 9.151, Val 9.461
Ep 2 (Iter 000015): Train 6.362, Val 6.876
Ep 3 (Iter 000025): Train 5.750, Val 6.634
Ep 5 (Iter 000040): Train 3.194, Val 6.324
Ep 7 (Iter 000055): Train 2.193, Val 6.201
...
Ep 14 (Iter 000125): Train 0.035, Val 6.936
Ep 15 (Iter 000130): Train 0.035, Val 6.938

Every effort moves you?"  "Yes--quite
insensible to the irony. She wanted him
vindicated--and by me!" ...`, split: 6.8, check: "훈련은 매끄럽게 진행되지만 **데이터가 소설 1편뿐이라 여전히 과대적합**됩니다(검증 손실 6.2 → 6.9). 스케줄러와 클리핑은 '안정성' 도구이지 과대적합 해결책이 아닙니다. 큰 데이터에서 효과가 드러납니다." },
    { type: "lab", id: "D-2", title: "5장 vs 부록 D 훈련 비교 실험", goal: "같은 조건에서 부가 기능 유무에 따른 학습 안정성과 결과를 비교한다",
      steps: ["공통 조건: 시드 123, 10 에포크, eval_freq=5", "실험 1: 5장 `train_model_simple` (lr 0.0004 고정)", "실험 2: `train_model` (peak 0.001, 웜업 20%, 코사인, 클리핑)", "실험 3: 실험 2에서 클리핑만 제거", "실험 4: **peak_lr 0.005** 로 높여 실험 2와 3 반복 → 클리핑 유무 차이 관찰", "훈련/검증 손실 곡선 4개를 한 그래프에 겹쳐 그리고 최저 검증 손실 비교"],
      check: ["4개 실험의 최저 검증 손실 표", "높은 학습률에서 클리핑 없는 실험의 불안정(손실 튐) 관찰 여부", "결론 3줄"],
      submit: "그래프 + 표 + 결론",
      answer: "작은 데이터에서는 최저 검증 손실 차이가 크지 않을 수 있음(6.1~6.3 근처). 학습률을 높이면 클리핑 없는 실험이 손실 스파이크나 수렴 실패를 보이는 경우가 많음. 결과가 학생마다 다를 수 있으니 '경향'을 해석하게 하세요." },
    { type: "lab", id: "D-3", title: "그레이디언트 노름 모니터링 대시보드", goal: "훈련 중 그레이디언트 노름을 기록해 클리핑이 실제로 얼마나 자주 작동하는지 확인한다",
      steps: ["`clip_grad_norm_` 의 **반환값**(클리핑 전 전체 노름)을 매 스텝 리스트에 기록하도록 `train_model` 수정", "클리핑이 작동한 스텝(노름 > 1.0)의 비율 계산", "스텝별 노름과 학습률을 2축 그래프로 함께 그리기", "웜업 구간과 감쇠 구간에서 노름 분포가 어떻게 다른지 서술"],
      check: ["스텝별 노름 그래프", "클리핑 작동 비율(%)", "구간별 노름 차이 해석"],
      submit: "수정 코드 + 그래프",
      answer: "total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float('inf')) 로 측정만 하거나, 실제 클리핑 호출의 반환값 사용. 웜업 전 구간도 측정하려면 클리핑 조건과 무관하게 노름을 계산하는 별도 줄을 두세요." },
    { type: "trouble", rows: [
      ["`ZeroDivisionError` (lr_increment)", "warmup_steps = 0 (데이터·에포크가 너무 적음)", "`max(1, int(0.2 * total_steps))`"],
      ["학습률 그래프가 직선", "`param_group[\"lr\"]` 갱신 누락", "모든 param_group에 lr 대입 확인"],
      ["peak_lr 이 의도와 다름", "옵티마이저 생성 시 lr 미지정 (기본 1e-3)", "`AdamW(..., lr=peak_lr)` 명시"],
      ["손실이 `nan`", "학습률 과대, 클리핑 누락", "peak_lr↓, 클리핑 위치(backward 뒤) 확인"],
      ["책과 저장소 코드가 다름", "출판 후 정오표 반영", "저장소 코드 주석(ORIG_BOOK_VERSION 등) 참고"],
    ] },
    { type: "quiz", qs: [
      { q: "훈련 초기에 학습률 웜업이 필요한 이유는?", a: "무작위 초기 가중치에서 큰 학습률로 시작하면 큰 업데이트로 발산하거나 불안정해지기 때문" },
      { q: "총 135 스텝, 웜업 20%일 때 웜업 스텝 수는?", a: "int(0.2 × 135) = 27" },
      { q: "코사인 감쇠에서 progress=0.5일 때 lr은 peak와 min 사이 어디인가?", a: "정확히 중간: min + (peak−min)×0.5×(1+cos(π/2)) = min + (peak−min)×0.5" },
      { q: "그레이디언트 `[[1,2],[2,4]]` 를 max_norm=1로 클리핑하면?", a: "노름 5이므로 모두 5로 나눔 → [[0.2,0.4],[0.4,0.8]]" },
      { q: "클리핑 코드는 훈련 루프의 어디에 위치해야 하나?", a: "loss.backward() 다음, optimizer.step() 이전" },
      { q: "부록 D 기법을 적용해도 이 예제에서 과대적합이 남는 이유는?", a: "근본 원인이 데이터 부족(소설 1편)이기 때문. 스케줄링·클리핑은 안정성 개선 도구" },
    ] },
    { type: "summary", items: [
      "웜업: initial_lr → peak_lr 선형 증가로 초기 불안정 방지",
      "코사인 감쇠: peak_lr → min_lr 부드럽게 감소",
      "학습률은 `optimizer.param_groups[i][\"lr\"]` 로 매 스텝 직접 설정",
      "clip_grad_norm_: 전체 그레이디언트 노름을 max_norm 이하로 (방향 유지)",
      "train_model = train_model_simple + 스케줄 + 클리핑",
      "작은 데이터의 과대적합은 데이터로 해결해야 함",
    ], next: "부록 E에서는 전체 가중치 대신 저랭크 행렬만 학습하는 LoRA로 6장 스팸 분류기를 효율적으로 미세 튜닝합니다." },
    { type: "credits" },
  ],
};
