module.exports = {
  title: "5장 레이블이 없는 데이터를 활용한 사전 훈련", short: "5장 사전 훈련",
  slides: [
    { type: "cover", kicker: "CHAPTER 5 · 실습 워크북", title: "레이블 없는 데이터로\n사전 훈련하기", subtitle: "손실 함수로 생성 품질을 측정하고, 훈련 루프로 GPT를 직접 학습시킨 뒤, 디코딩 전략과 OpenAI GPT-2 가중치 로드까지 실습합니다", meta: "교재: 5장 (5.1~5.5)  |  노트북: Chapter05/01_main-chapter-code/ch05.ipynb  |  소요: 8시간 (4회차)  |  GPU 권장(필수 아님)", chips: ["크로스 엔트로피", "혼잡도", "훈련 루프", "온도·top-k", "GPT-2 가중치"], hi: 2 },
    { type: "cards", title: "학습 목표", tag: { text: "목표", kind: "concept" }, cards: [
      { h: "손실과 혼잡도", t: "생성 결과를 **크로스 엔트로피 손실**과 **혼잡도(perplexity)** 로 수치화한다" },
      { h: "훈련 루프", t: "`train_model_simple` 로 GPT를 학습시키고 훈련·검증 손실 곡선을 해석한다" },
      { h: "디코딩 전략", t: "**온도 스케일링**과 **top-k 샘플링**으로 생성의 다양성을 제어한다" },
      { h: "가중치 저장·로드", t: "`state_dict` 저장/로드와 OpenAI GPT-2 124M 가중치를 우리 모델에 이식한다" },
    ] },
    { type: "steps", title: "이 장의 흐름", steps: [
      { h: "평가 지표", t: ["텍스트 생성", "크로스 엔트로피", "혼잡도", "5.1절"] },
      { h: "훈련", t: ["데이터 분할", "훈련 루프", "손실 곡선", "5.2절"] },
      { h: "디코딩", t: ["온도 스케일링", "top-k", "generate 함수", "5.3절"] },
      { h: "저장·로드", t: ["state_dict", "옵티마이저 포함 체크포인트", "5.4절"] },
      { h: "GPT-2 로드", t: ["텐서플로 체크포인트", "가중치 매핑", "5.5절"] },
    ], foot: "실습 시간 감각: 5.2절 훈련은 노트북 CPU 약 5~10분, GPU 수십 초입니다. 5.5절 GPT-2 124M 다운로드는 약 500MB입니다." },
    { type: "code", lang: "bash", title: "실습 준비: 필요한 파일", code:
`(.venv) $ mkdir -p ~/llm/my-labs/ch05 && cd ~/llm/my-labs/ch05
(.venv) $ SRC=~/llm/llm-from-scratch-workbook/Chapter05/01_main-chapter-code
(.venv) $ cp $SRC/ch05.ipynb $SRC/previous_chapters.py $SRC/gpt_download.py .
(.venv) $ cp ~/llm/llm-from-scratch-workbook/Chapter02/01_main-chapter-code/the-verdict.txt .

# previous_chapters.py 에 들어 있는 것 (2~4장 결과물)
(.venv) $ grep -n "^def \\|^class " previous_chapters.py
#  GPTDatasetV1, create_dataloader_v1, MultiHeadAttention, LayerNorm,
#  GELU, FeedForward, TransformerBlock, GPTModel, generate_text_simple

# tensorflow 설치 확인 (5.5절 GPT-2 가중치용)
(.venv) $ python -c "import tensorflow as tf; print(tf.__version__)"`, points: [
      "`previous_chapters.py` = 2~4장 코드를 모은 모듈. 직접 만든 `my_data.py` 등으로 대체해도 됨",
      "`gpt_download.py` = OpenAI GPT-2 체크포인트를 받아 넘파이 딕셔너리로 읽는 도우미",
      "Colab은 노트북 안의 `!wget` 셀이 같은 일을 합니다",
      "GPU가 있으면 코드가 자동으로 `cuda` 장치를 사용합니다",
    ] },

    { type: "section", num: "1", title: "텍스트 생성 모델 평가", desc: "5.1절 · 크로스 엔트로피 손실과 혼잡도" },
    { type: "codeout", title: "5.1.1 유틸리티 함수와 학습 전 생성 결과", desc: "텍스트↔토큰 ID 변환을 함수로 묶고, 문맥 길이를 256으로 줄인 설정을 사용합니다.", file: "ch05.ipynb", code:
`import torch
from previous_chapters import GPTModel, generate_text_simple
import tiktoken

GPT_CONFIG_124M = {
    "vocab_size": 50257, "context_length": 256,  # 원본 1024
    "emb_dim": 768, "n_heads": 12, "n_layers": 12,
    "drop_rate": 0.1, "qkv_bias": False }
torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M); model.eval()

def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={'<|endoftext|>'})
    return torch.tensor(encoded).unsqueeze(0)  # 배치 차원 추가

def token_ids_to_text(token_ids, tokenizer):
    return tokenizer.decode(token_ids.squeeze(0).tolist())

tokenizer = tiktoken.get_encoding("gpt2")
token_ids = generate_text_simple(model=model,
    idx=text_to_token_ids("Every effort moves you", tokenizer),
    max_new_tokens=10, context_size=256)
print(token_ids_to_text(token_ids, tokenizer))`, out:
`Every effort moves you
rentingetic wasnم refres
RexMeCHicular stren`, split: 7.8, check: "문맥 길이를 1024 → **256** 으로 줄인 이유: 노트북 PC에서도 빠르게 훈련하기 위해서입니다. 5.5절에서 GPT-2 가중치를 불러올 때는 다시 1024로 맞춥니다." },
    { type: "steps", title: "5.1.2 손실 계산 5단계", lead: "입력 `every effort moves` → 타깃 ` effort moves you` 처럼, 각 위치에서 **정답 토큰에 모델이 준 확률**이 높을수록 좋은 모델입니다.", steps: [
      { h: "로짓", t: ["`model(inputs)`", "(2, 3, 50257)"] },
      { h: "확률", t: ["`softmax(dim=-1)`", "위치마다 합 1"] },
      { h: "정답 확률", t: ["타깃 ID 위치의 확률만 추출", "(6,)"] },
      { h: "로그 평균", t: ["`log` → `mean`", "≈ -10.79"] },
      { h: "음수화", t: ["× (-1)", "**크로스 엔트로피** ≈ 10.79"] },
    ], foot: "훈련 목표 = 정답 토큰 확률을 1에 가깝게 = 로그 확률을 0에 가깝게 = **음의 평균 로그 확률(손실)을 0에 가깝게**" },
    { type: "codeout", title: "5.1.2 크로스 엔트로피를 단계별로 계산", file: "ch05.ipynb", code:
`inputs = torch.tensor([[16833, 3626, 6100],   # ["every effort moves",
                       [40,    1107, 588]])   #  "I really like"]
targets = torch.tensor([[3626, 6100, 345  ],  # [" effort moves you",
                        [1107,  588, 11311]]) #  " really like chocolate"]
with torch.no_grad():
    logits = model(inputs)
probas = torch.softmax(logits, dim=-1)
print(probas.shape)

text_idx = 0
target_probas_1 = probas[text_idx, [0, 1, 2], targets[text_idx]]
text_idx = 1
target_probas_2 = probas[text_idx, [0, 1, 2], targets[text_idx]]
print("텍스트 1:", target_probas_1)

log_probas = torch.log(torch.cat((target_probas_1, target_probas_2)))
avg_log_probas = torch.mean(log_probas)
neg_avg_log_probas = avg_log_probas * -1
print(neg_avg_log_probas)`, out:
`torch.Size([2, 3, 50257])

텍스트 1: tensor([7.4540e-05,
                  3.1061e-05,
                  1.1563e-05])

log_probas:
[-9.5042, -10.3796, -11.3677,
 -11.4798, -9.7764, -12.2561]

tensor(10.7940)`, split: 7.4, check: "학습 전 정답 확률은 약 **1/50257 ≈ 2e-5** 수준입니다. `probas[i, [0,1,2], targets[i]]` 는 팬시 인덱싱으로 (위치, 정답 ID) 쌍의 확률을 한 번에 꺼냅니다." },
    { type: "codeout", title: "5.1.2 파이토치 cross_entropy와 혼잡도", file: "ch05.ipynb", code:
`print("로짓 크기:", logits.shape)
print("타깃 크기:", targets.shape)

logits_flat = logits.flatten(0, 1)
targets_flat = targets.flatten()
print("펼친 로짓:", logits_flat.shape)
print("펼친 타깃:", targets_flat.shape)

loss = torch.nn.functional.cross_entropy(
    logits_flat, targets_flat)
print(loss)

perplexity = torch.exp(loss)
print(perplexity)`, out:
`로짓 크기: torch.Size([2, 3, 50257])
타깃 크기: torch.Size([2, 3])
펼친 로짓: torch.Size([6, 50257])
펼친 타깃: torch.Size([6])

tensor(10.7940)   ← 직접 계산과 동일

tensor(48725.8203)`, check: "**혼잡도 = exp(손실)**. 모델이 다음 토큰을 고를 때 '약 48,726개 후보 사이에서 헷갈리는 수준'이라는 뜻입니다. 어휘 크기 50,257에 가까우니 거의 찍기 수준이죠." },
    { type: "lab", id: "5-1", title: "크로스 엔트로피 손계산 검증", goal: "작은 어휘 예제로 크로스 엔트로피·혼잡도를 손과 코드로 계산해 의미를 체득한다",
      steps: ["어휘 4개, 위치 2개짜리 로짓 `torch.tensor([[2.0, 1.0, 0.1, -1.0], [0.5, 2.5, 0.0, 0.3]])` 와 타깃 `[0, 1]` 준비", "각 행 소프트맥스와 정답 확률을 손으로 계산 (계산기 사용 가능)", "`-mean(log(p))` 로 손실, `exp(손실)` 로 혼잡도 계산", "`F.cross_entropy` 결과와 비교", "모든 로짓이 0(균등 분포)일 때 혼잡도가 어휘 크기 4와 같아짐을 확인", "어휘 크기 50257일 때 '완전 무작위 모델'의 손실 `ln(50257)` 계산"],
      check: ["손계산과 코드 결과 소수 3자리 일치", "균등 분포에서 혼잡도 = 4", "ln(50257) ≈ 10.82 와 학습 전 손실 10.79 비교"],
      submit: "계산표 + 코드",
      answer: "행1 softmax ≈ [0.6381, 0.2347, 0.0954, 0.0318] → 정답 p=0.6381\n행2 softmax ≈ [0.1019, 0.7529, 0.0618, 0.0834] → 정답 p=0.7529\n손실 = -(ln0.6381 + ln0.7529)/2 ≈ 0.367, 혼잡도 ≈ 1.44\nln(50257)=10.825 → 학습 전 모델은 무작위 추측과 거의 같음." },
    { type: "codeout", title: "5.1.3 훈련·검증 데이터 분할", file: "ch05.ipynb", code:
`with open("the-verdict.txt", "r", encoding="utf-8") as f:
    text_data = f.read()
print("문자:", len(text_data))
print("토큰:", len(tokenizer.encode(text_data)))

from previous_chapters import create_dataloader_v1
train_ratio = 0.90
split_idx = int(train_ratio * len(text_data))
train_data = text_data[:split_idx]
val_data = text_data[split_idx:]

torch.manual_seed(123)
train_loader = create_dataloader_v1(train_data,
    batch_size=2, max_length=256, stride=256,
    drop_last=True, shuffle=True, num_workers=0)
val_loader = create_dataloader_v1(val_data,
    batch_size=2, max_length=256, stride=256,
    drop_last=False, shuffle=False, num_workers=0)`, out:
`문자: 20479
토큰: 5145

훈련 데이터 로더:
torch.Size([2, 256]) torch.Size([2, 256])
... (총 9개 배치)

검증 데이터 로더:
torch.Size([2, 256]) torch.Size([2, 256])
(1개 배치)

훈련 토큰 수: 4608
검증 토큰 수: 512`, check: "교육용으로 아주 작은 데이터셋(소설 1편)을 씁니다. 실제 GPT-2 수준 사전 훈련에는 수십억 토큰이 필요합니다. 데이터가 작으니 곧 **과대적합**이 나타납니다." },
    { type: "code", title: "5.1.3 배치·로더 단위 손실 함수", file: "ch05.ipynb", code:
`def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())
    return loss

def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        # num_batches가 데이터 로더의 배치 개수보다 크면 맞춥니다.
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    return total_loss / num_batches

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
torch.manual_seed(123)
with torch.no_grad():
    train_loss = calc_loss_loader(train_loader, model, device)
    val_loss = calc_loss_loader(val_loader, model, device)
print("훈련 손실:", train_loss)   # 10.9876
print("검증 손실:", val_loss)     # 10.9811`, points: [
      "`calc_loss_batch`: 배치 하나의 평균 손실 (텐서 반환 → `backward()` 가능)",
      "`calc_loss_loader`: 여러 배치의 평균 손실 (`.item()` 으로 파이썬 숫자)",
      "`num_batches`: 평가 시간을 줄이려고 일부 배치만 사용",
      "`model.to(device)` 는 nn.Module 이면 재할당 불필요",
      "학습 전 손실 ≈ 10.98 ≈ ln(50257)",
    ] },

    { type: "section", num: "2", title: "LLM 훈련하기", desc: "5.2절 · train_model_simple, 손실 곡선, 과대적합" },
    { type: "steps", title: "훈련 루프 한 스텝의 구조", steps: [
      { h: "zero_grad", t: ["이전 배치 그레이디언트 초기화", "`optimizer.zero_grad()`"] },
      { h: "손실 계산", t: ["정방향 계산", "`calc_loss_batch`"] },
      { h: "역전파", t: ["그레이디언트 계산", "`loss.backward()`"] },
      { h: "가중치 갱신", t: ["AdamW 업데이트", "`optimizer.step()`"] },
      { h: "주기적 평가", t: ["`eval_freq` 스텝마다", "훈련·검증 손실 기록", "에포크마다 샘플 생성"] },
    ], foot: "부록 A.7의 일반적인 파이토치 훈련 루프와 같은 구조입니다. 부록 D에서 학습률 웜업, 코사인 감쇠, 그레이디언트 클리핑을 추가합니다." },
    { type: "code", title: "5.2 train_model_simple", file: "ch05.ipynb  (gpt_train.py 에도 포함)", code:
`def train_model_simple(model, train_loader, val_loader, optimizer, device, num_epochs,
                       eval_freq, eval_iter, start_context, tokenizer):
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()  # 모델을 훈련 모드로 설정합니다.
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad() # 이전 배치 반복에서 얻은 손실의 그레이디언트를 초기화합니다.
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward() # 손실의 그레이디언트를 계산합니다.
            optimizer.step() # 손실의 그레이디언트를 사용하여 모델 가중치를 업데이트합니다.
            tokens_seen += input_batch.numel()
            global_step += 1

            if global_step % eval_freq == 0:   # 추가적인 평가 단계
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"에포크 {epoch+1} (Step {global_step:06d}): "
                      f"훈련 손실 {train_loss:.3f}, 검증 손실 {val_loss:.3f}")

        generate_and_print_sample(model, tokenizer, device, start_context)
    return train_losses, val_losses, track_tokens_seen

def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss

def generate_and_print_sample(model, tokenizer, device, start_context):
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text_simple(model=model, idx=encoded,
                                         max_new_tokens=50, context_size=context_size)
    decoded_text = token_ids_to_text(token_ids, tokenizer)
    print(decoded_text.replace("\\n", " "))
    model.train()`, points: [
      "`model.train()` / `model.eval()` 전환: 드롭아웃 켜기/끄기",
      "평가와 생성 후에는 반드시 다시 `model.train()`",
      "`tokens_seen`: 지금까지 처리한 토큰 수 → 손실 곡선의 두 번째 x축",
      "`eval_iter`: 평가에 쓸 배치 수 (속도 조절)",
    ], points2: [
      "`generate_and_print_sample`: 에포크마다 같은 프롬프트로 생성 → 학습 진행을 눈으로 확인",
      "`replace(\"\\n\", \" \")`: 출력을 한 줄로",
      "이 세 함수는 6·7장에서도 재사용",
    ] },
    { type: "codeout", title: "5.2 훈련 실행 (10 에포크)", file: "ch05.ipynb", code:
`torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
model.to(device)
optimizer = torch.optim.AdamW(
    model.parameters(), lr=0.0004, weight_decay=0.1)

num_epochs = 10
train_losses, val_losses, tokens_seen = \\
    train_model_simple(
        model, train_loader, val_loader,
        optimizer, device,
        num_epochs=num_epochs,
        eval_freq=5, eval_iter=5,
        start_context="Every effort moves you",
        tokenizer=tokenizer)`, out:
`에포크 1 (Step 000000): 훈련 9.818, 검증 9.928
에포크 1 (Step 000005): 훈련 8.065, 검증 8.335
Every effort moves you,,,,,,,,,,,,.
에포크 2 (Step 000010): 훈련 6.622, 검증 7.051
...
Every effort moves you, and, and, and, and, ...
에포크 5 (Step 000040): 훈련 4.340, 검증 6.246
...
에포크 8 (Step 000070): 훈련 1.879, 검증 6.228
에포크 9 (Step 000080): 훈련 1.174, 검증 6.250
에포크 10 (Step 000085): 훈련 0.901, 검증 6.328
Every effort moves you?"  "Yes--quite insensible
to the irony. She wanted him vindicated--and by
me!"  He placed them at my elbow and as I turned,`, split: 5.6, check: "훈련 손실은 0.9까지 떨어지지만 검증 손실은 6.1~6.3에서 멈춥니다. 마지막 생성문은 **소설 원문을 그대로 외운 것**입니다 → 전형적인 과대적합." },
    { type: "bullets", title: "손실 곡선 읽는 법", lead: "`plot_losses` 로 그린 그래프에서 훈련 손실과 검증 손실의 **간격**이 과대적합의 신호입니다.", bullets: [
      "초반: 두 손실이 함께 빠르게 감소 → 일반적인 언어 패턴(빈도 높은 단어, 쉼표 등) 학습",
      "중반(약 2 에포크 이후): 검증 손실이 정체 → 새로운 텍스트에 일반화되는 지식이 더 늘지 않음",
      "후반: 훈련 손실만 계속 감소 → **암기(memorization)**",
      "원인: 데이터가 소설 1편(약 5천 토큰)뿐인데 모델은 1억 6천만 파라미터",
      "해결: 더 많은 데이터, 드롭아웃·가중치 감쇠 강화, **조기 종료**, 디코딩에서 무작위성 추가(5.3절)",
      "실전 사전 훈련은 데이터가 충분히 커서 보통 **1 에포크 내외**만 학습",
    ], side: { title: "AdamW 하이퍼파라미터", dark: true, text: ["`lr=0.0004`: 학습률", "`weight_decay=0.1`: 가중치 감쇠 (L2 정규화와 유사, 과대적합 완화)", "AdamW는 감쇠를 그레이디언트와 분리해 적용 → LLM 훈련의 표준 옵티마이저"] } },
    { type: "lab", id: "5-2", title: "나의 첫 GPT 훈련과 시간 측정", goal: "직접 GPT를 훈련시키고 장비별 소요 시간, 손실 곡선, 생성 결과를 기록한다",
      steps: ["노트북 코드 그대로 10 에포크 훈련, `time.perf_counter()` 로 전체 시간 측정", "`plot_losses` 로 그래프를 그려 `loss-plot.png` 저장", "에포크 1, 5, 10의 생성 문장을 기록하고 변화 서술", "검증 손실이 **최소였던 스텝**을 찾아 기록", "CPU와 GPU(Colab T4) 두 환경에서 각각 실행해 시간 비교 (가능한 학생만)", "`lr` 을 0.0001, 0.001 로 바꿔 각 1회 훈련 → 최종 훈련·검증 손실 비교"],
      check: ["최종 훈련 손실 ≈ 0.9, 검증 ≈ 6.3 근처 재현", "손실 그래프 저장", "학습률별 결과 표"],
      submit: "그래프 + 시간·손실 표 + 생성 문장 3개",
      answer: "환경에 따라 수치가 약간 다를 수 있음(특히 GPU/MPS). lr 0.001은 초반 손실 감소가 빠르지만 불안정할 수 있고, 0.0001은 10 에포크로 충분히 내려가지 않음. 검증 손실 최소는 대략 step 50~60 근처." },
    { type: "lab", id: "5-3", title: "조기 종료와 최적 체크포인트 저장", goal: "검증 손실이 가장 낮을 때의 모델을 자동으로 저장하도록 훈련 루프를 개선한다",
      steps: ["`train_model_simple` 을 복사해 `train_with_best(...)` 작성", "평가 시점마다 `val_loss < best_val` 이면 `torch.save(model.state_dict(), 'best.pth')` 후 best 갱신", "`patience=3` 번 연속으로 개선이 없으면 훈련 중단(조기 종료)", "15 에포크로 설정해 실행하고 실제로 몇 스텝에서 멈췄는지 확인", "`best.pth` 를 불러와 생성 결과를 10 에포크 최종 모델과 비교"],
      check: ["best.pth 저장 로그 출력", "조기 종료 스텝 기록", "best 모델이 원문 암기가 덜함을 관찰"],
      submit: "개선된 함수 코드 + 실행 로그",
      answer: "best_val=float('inf'); wait=0; if val<best_val: best_val=val; wait=0; save else: wait+=1; if wait>=patience: return ... 중첩 루프에서 빠져나오려면 플래그 사용. 검증 손실 최소 지점 모델은 문법은 덜 다듬어졌지만 원문을 덜 그대로 복제함." },

    { type: "section", num: "3", title: "무작위성을 제어하는 디코딩 전략", desc: "5.3절 · 온도 스케일링, top-k 샘플링, 개선된 generate 함수" },
    { type: "codeout", title: "5.3.1 탐욕적 선택 vs 확률적 샘플링", desc: "9개 단어짜리 장난감 어휘로 다음 토큰 선택 방식을 비교합니다.", file: "ch05.ipynb", code:
`vocab = {"closer": 0, "every": 1, "effort": 2, "forward": 3,
         "inches": 4, "moves": 5, "pizza": 6, "toward": 7, "you": 8}
inverse_vocab = {v: k for k, v in vocab.items()}
next_token_logits = torch.tensor(
    [4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79])

probas = torch.softmax(next_token_logits, dim=0)
print(inverse_vocab[torch.argmax(probas).item()])

def print_sampled_tokens(probas):
    torch.manual_seed(123)
    sample = [torch.multinomial(probas, num_samples=1).item()
              for i in range(1_000)]
    sampled_ids = torch.bincount(torch.tensor(sample),
                                 minlength=len(probas))
    for i, freq in enumerate(sampled_ids):
        print(f"{freq} x {inverse_vocab[i]}")

print_sampled_tokens(probas)`, out:
`argmax → forward

1000번 샘플링:
 71 x closer
  2 x every
  0 x effort
544 x forward
  2 x inches
  1 x moves
  0 x pizza
376 x toward
  4 x you`, split: 7.6, check: "`torch.multinomial` 은 확률에 **비례해서** 뽑아 대부분 forward/toward, 가끔 다른 단어가 나옵니다 (argmax는 항상 같은 답). 개수는 버전마다 조금 다릅니다." },
    { type: "codeout", title: "5.3.1 온도 스케일링", file: "ch05.ipynb", code:
`def softmax_with_temperature(logits, temperature):
    scaled_logits = logits / temperature
    return torch.softmax(scaled_logits, dim=0)

temperatures = [1, 0.1, 5]  # 원본, 낮은 온도, 높은 온도
scaled_probas = [softmax_with_temperature(next_token_logits, T)
                 for T in temperatures]

print_sampled_tokens(scaled_probas[1])  # T = 0.1
print_sampled_tokens(scaled_probas[2])  # T = 5`, out:
`[T = 0.1]  거의 argmax와 같음
992 x forward
  8 x toward
  0 x (나머지 전부)

[T = 5]  거의 균등 분포
153 x closer    68 x every
 55 x effort   223 x forward
102 x inches    50 x moves
 43 x pizza    218 x toward
 88 x you`, check: "**T < 1**: 분포가 뾰족 → 결정적, 안전, 단조로움 / **T > 1**: 분포가 평평 → 다양, 창의적, 엉뚱함 (pizza가 43번!)" },
    { type: "codeout", title: "5.3.2 top-k 샘플링", file: "ch05.ipynb", code:
`top_k = 3
top_logits, top_pos = torch.topk(next_token_logits, top_k)
print("탑-k 로짓:", top_logits)
print("탑-k 위치:", top_pos)

new_logits = torch.where(
    condition=next_token_logits < top_logits[-1],
    input=torch.tensor(float("-inf")),
    other=next_token_logits
)
print(new_logits)

topk_probas = torch.softmax(new_logits, dim=0)
print(topk_probas)`, out:
`탑-k 로짓: tensor([6.7500, 6.2800, 4.5100])
탑-k 위치: tensor([3, 7, 0])

tensor([4.5100, -inf, -inf, 6.7500, -inf,
        -inf, -inf, 6.2800, -inf])

tensor([0.0615, 0.0000, 0.0000, 0.5775,
        0.0000, 0.0000, 0.0000, 0.3610,
        0.0000])`, check: "상위 k개 밖의 토큰은 확률 0 → 온도를 높여도 **pizza 같은 엉뚱한 토큰은 절대 나오지 않습니다**. 실전에서는 top-k와 온도를 함께 씁니다." },
    { type: "code", title: "5.3.3 개선된 generate 함수", file: "ch05.ipynb  (6·7장에서 재사용)", code:
`def generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None, eos_id=None):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]

        # 탑-k 샘플링으로 로짓을 필터링합니다.
        if top_k is not None:
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1]
            logits = torch.where(logits < min_val, torch.tensor(float("-inf")).to(logits.device), logits)

        # 온도 스케일링을 적용합니다.
        if temperature > 0.0:
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)  # (batch_size, context_len)
            idx_next = torch.multinomial(probs, num_samples=1)  # (batch_size, 1)
        # 온도 스케일링을 사용하지 않는 경우 그리디 샘플링
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)  # (batch_size, 1)

        if idx_next == eos_id:  # EoS 토큰을 만나면 생성을 중단합니다.
            break

        idx = torch.cat((idx, idx_next), dim=1)  # (batch_size, num_tokens+1)
    return idx

torch.manual_seed(123)
token_ids = generate(model=model,
    idx=text_to_token_ids("Every effort moves you", tokenizer),
    max_new_tokens=15, context_size=GPT_CONFIG_124M["context_length"],
    top_k=25, temperature=1.4)
print(token_ids_to_text(token_ids, tokenizer))
# Every effort moves you know began to happen a little wild--I was such a sketch of enough`, points: [
      "`temperature=0.0` 이면 기존 탐욕적 디코딩과 같음 (하위 호환)",
      "순서: **top-k 필터 → 온도 → 소프트맥스 → 샘플링**",
      "`eos_id`: `<|endoftext|>`(50256) 가 나오면 조기 종료 → 7장에서 사용",
      "`idx_next == eos_id` 는 배치 크기 1을 가정한 비교",
      "결과 문장이 원문 암기에서 벗어나 새로운 조합이 나옴",
    ] },
    { type: "fill", id: "5-4", title: "top-p(누적 확률) 샘플링 직접 구현", desc: "top-k 대신 누적 확률이 p를 넘을 때까지의 토큰만 남기는 **top-p(nucleus) 샘플링** 필터를 완성하세요.", code:
`def top_p_filter(logits, p=0.9):
    # logits: (batch, vocab)
    sorted_logits, sorted_idx = torch.sort(logits, descending=____, dim=-1)   # (A)
    probs = torch.softmax(sorted_logits, dim=-1)
    cum_probs = torch.____(probs, dim=-1)                                      # (B)

    # 누적 확률이 p를 넘는 위치 (단, 첫 토큰은 항상 남김)
    remove = cum_probs > p
    remove[..., 1:] = remove[..., ____].clone()                               # (C)
    remove[..., 0] = False

    sorted_logits[remove] = ____                                              # (D)
    # 원래 순서로 되돌리기
    out = torch.empty_like(logits)
    out.scatter_(-1, ____, sorted_logits)                                     # (E)
    return out

logits = torch.tensor([[4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79]])
print(torch.softmax(top_p_filter(logits, p=0.9), dim=-1))`, hints: ["(A) 큰 것부터 정렬", "(B) 누적합 함수", "(C) 한 칸 오른쪽으로 밀기: 경계 토큰을 포함시키기 위함", "(D) 소프트맥스 후 0이 되는 값", "(E) 정렬 전 원래 인덱스", "검증: p=0.9이면 forward, toward만 남음 (원 확률 0.5721, 0.3576 → 재정규화 약 0.615, 0.385)"],
      answer: "(A) True  (B) cumsum  (C) :-1  (D) float('-inf')  (E) sorted_idx\n원 확률: forward 0.5721, toward 0.3576, closer 0.0610 ... 누적 0.572→0.930 이므로 forward, toward 두 개만 남고 재정규화하면 약 [0.615, 0.385]." },
    { type: "lab", id: "5-5", title: "디코딩 전략 비교 실험", goal: "온도와 top-k 조합이 생성 품질과 다양성에 미치는 영향을 표로 정리한다",
      steps: ["5.2절에서 훈련한 모델(또는 best.pth) 사용", "온도 [0.0, 0.7, 1.0, 1.4, 2.0] × top_k [None, 5, 25, 100] 조합 20개에 대해 각 3개 문장 생성 (시드 고정 후 3회)", "각 조합의 **고유 토큰 비율**(서로 다른 토큰 수 / 전체 생성 토큰 수)을 다양성 지표로 계산", "원문 `the-verdict.txt` 에 그대로 존재하는 8-gram 비율을 **암기 지표**로 계산", "두 지표를 표·히트맵으로 그리고 '가장 좋은' 조합을 근거와 함께 선택"],
      check: ["20개 조합 모두 결과 존재", "온도↑ → 다양성↑, 암기↓ 경향 확인", "선택한 조합의 근거 서술"],
      submit: "결과 표 + 히트맵 + 선택 근거",
      answer: "8-gram 암기율: 생성 토큰 ID 리스트에서 연속 8개 튜플을 만들고 원문 토큰 8-gram 집합에 포함되는 비율. 온도 0은 다양성 낮고 암기 높음, 온도 2.0 + top_k None은 무의미한 토큰 증가. 일반적으로 T 0.7~1.0, top_k 25~50이 균형." },

    { type: "section", num: "4", title: "모델 저장과 로드", desc: "5.4절 · state_dict, 옵티마이저 상태를 포함한 체크포인트" },
    { type: "code", title: "5.4 파이토치로 모델 저장하고 불러오기", file: "ch05.ipynb", code:
`# 1) 모델 가중치만 저장
torch.save(model.state_dict(), "model.pth")

# 2) 불러오기: 같은 구조의 모델을 먼저 만든 뒤 가중치 로드
model = GPTModel(GPT_CONFIG_124M)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.load_state_dict(torch.load("model.pth", map_location=device, weights_only=True))
model.eval();

# 3) 훈련 재개용: 옵티마이저 상태까지 저장
torch.save({
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    },
    "model_and_optimizer.pth"
)

checkpoint = torch.load("model_and_optimizer.pth", weights_only=True)
model = GPTModel(GPT_CONFIG_124M)
model.load_state_dict(checkpoint["model_state_dict"])
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.1)
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
model.train();`, points: [
      "`state_dict`: 층 이름 → 파라미터 텐서 딕셔너리",
      "`map_location`: GPU에서 저장한 모델을 CPU에서 열 때 필수",
      "`weights_only=True`: 임의 코드 실행을 막는 안전한 로딩",
      "AdamW는 파라미터별 **이동 평균(모멘텀)** 을 가짐 → 이어서 훈련하려면 옵티마이저도 저장",
      "model.pth 약 650MB, 옵티마이저 포함 시 약 3배 (모멘텀 2개 추가)",
    ] },

    { type: "section", num: "5", title: "OpenAI GPT-2 가중치 로드", desc: "5.5절 · 공개 체크포인트를 우리 GPTModel 에 이식하기" },
    { type: "codeout", title: "5.5 GPT-2 124M 체크포인트 다운로드", file: "ch05.ipynb", code:
`# pip install tensorflow tqdm
import torch._dynamo   # TensorFlow 보다 먼저 로드 (최신 버전 조합의 LLVM 충돌 방지)
from gpt_download import download_and_load_gpt2

settings, params = download_and_load_gpt2(
    model_size="124M", models_dir="gpt2")

print("설정:", settings)
print("파라미터 딕셔너리 키:", params.keys())
print("토큰 임베딩 가중치 텐서의 차원:",
      params["wte"].shape)`, out:
`checkpoint      : 77.0
encoder.json    : 1.04M
hparams.json    : 90.0
model.ckpt.data-00000-of-00001: 498M
model.ckpt.index: 5.21k
model.ckpt.meta : 471k
vocab.bpe       : 456k

설정: {'n_vocab': 50257, 'n_ctx': 1024,
       'n_embd': 768, 'n_head': 12,
       'n_layer': 12}
파라미터 딕셔너리 키:
  dict_keys(['blocks', 'b', 'g', 'wpe', 'wte'])
토큰 임베딩 가중치 텐서의 차원: (50257, 768)`, check: "한 번 받으면 `gpt2/124M/` 폴더에 저장되어 다음에는 다운로드를 건너뜁니다. 355M(약 1.4GB)은 7장에서 사용합니다. 다운로드가 막히면 `gpt_download.py` 의 백업 URL을 확인하세요." },
    { type: "table", title: "5.5 이름 매핑: OpenAI 체크포인트 → 우리 GPTModel", head: ["OpenAI params 키", "우리 모델 속성", "비고"], colW: [4.4, 4.6, 3.1], rows: [
      ["`wte` / `wpe`", "`tok_emb.weight` / `pos_emb.weight`", "토큰·위치 임베딩"],
      ["`blocks[b].attn.c_attn.w`", "`att.W_query/W_key/W_value.weight`", "3등분 후 **전치(.T)**"],
      ["`blocks[b].attn.c_attn.b`", "`att.W_query/W_key/W_value.bias`", "그래서 `qkv_bias=True`"],
      ["`blocks[b].attn.c_proj`", "`att.out_proj`", "가중치 전치"],
      ["`blocks[b].mlp.c_fc` / `c_proj`", "`ff.layers[0]` / `ff.layers[2]`", "가중치 전치"],
      ["`blocks[b].ln_1` / `ln_2` (g, b)", "`norm1` / `norm2` (scale, shift)", "g=scale, b=shift"],
      ["`g`, `b` (최상위)", "`final_norm.scale/shift`", "최종 정규화"],
      ["`wte` (재사용)", "`out_head.weight`", "**가중치 묶기**"],
    ], note: "텐서플로 Conv1D 가중치는 (in, out) 모양이라 PyTorch Linear (out, in) 에 넣으려면 전치가 필요합니다." },
    { type: "code", title: "5.5 load_weights_into_gpt", file: "ch05.ipynb", code:
`model_configs = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}
NEW_CONFIG = GPT_CONFIG_124M.copy()
NEW_CONFIG.update(model_configs["gpt2-small (124M)"])
NEW_CONFIG.update({"context_length": 1024, "qkv_bias": True})
gpt = GPTModel(NEW_CONFIG); gpt.eval()

def assign(left, right):
    if left.shape != right.shape:
        raise ValueError(f"크기가 다릅니다. left: {left.shape}, right: {right.shape}")
    return torch.nn.Parameter(torch.tensor(right))

import numpy as np
def load_weights_into_gpt(gpt, params):
    gpt.pos_emb.weight = assign(gpt.pos_emb.weight, params['wpe'])
    gpt.tok_emb.weight = assign(gpt.tok_emb.weight, params['wte'])
    for b in range(len(params["blocks"])):
        q_w, k_w, v_w = np.split((params["blocks"][b]["attn"]["c_attn"])["w"], 3, axis=-1)
        gpt.trf_blocks[b].att.W_query.weight = assign(gpt.trf_blocks[b].att.W_query.weight, q_w.T)
        gpt.trf_blocks[b].att.W_key.weight = assign(gpt.trf_blocks[b].att.W_key.weight, k_w.T)
        gpt.trf_blocks[b].att.W_value.weight = assign(gpt.trf_blocks[b].att.W_value.weight, v_w.T)

        q_b, k_b, v_b = np.split((params["blocks"][b]["attn"]["c_attn"])["b"], 3, axis=-1)
        gpt.trf_blocks[b].att.W_query.bias = assign(gpt.trf_blocks[b].att.W_query.bias, q_b)
        gpt.trf_blocks[b].att.W_key.bias = assign(gpt.trf_blocks[b].att.W_key.bias, k_b)
        gpt.trf_blocks[b].att.W_value.bias = assign(gpt.trf_blocks[b].att.W_value.bias, v_b)

        gpt.trf_blocks[b].att.out_proj.weight = assign(gpt.trf_blocks[b].att.out_proj.weight,
            params["blocks"][b]["attn"]["c_proj"]["w"].T)
        gpt.trf_blocks[b].att.out_proj.bias = assign(gpt.trf_blocks[b].att.out_proj.bias,
            params["blocks"][b]["attn"]["c_proj"]["b"])

        gpt.trf_blocks[b].ff.layers[0].weight = assign(gpt.trf_blocks[b].ff.layers[0].weight,
            params["blocks"][b]["mlp"]["c_fc"]["w"].T)
        gpt.trf_blocks[b].ff.layers[0].bias = assign(gpt.trf_blocks[b].ff.layers[0].bias,
            params["blocks"][b]["mlp"]["c_fc"]["b"])
        gpt.trf_blocks[b].ff.layers[2].weight = assign(gpt.trf_blocks[b].ff.layers[2].weight,
            params["blocks"][b]["mlp"]["c_proj"]["w"].T)
        gpt.trf_blocks[b].ff.layers[2].bias = assign(gpt.trf_blocks[b].ff.layers[2].bias,
            params["blocks"][b]["mlp"]["c_proj"]["b"])

        gpt.trf_blocks[b].norm1.scale = assign(gpt.trf_blocks[b].norm1.scale, params["blocks"][b]["ln_1"]["g"])
        gpt.trf_blocks[b].norm1.shift = assign(gpt.trf_blocks[b].norm1.shift, params["blocks"][b]["ln_1"]["b"])
        gpt.trf_blocks[b].norm2.scale = assign(gpt.trf_blocks[b].norm2.scale, params["blocks"][b]["ln_2"]["g"])
        gpt.trf_blocks[b].norm2.shift = assign(gpt.trf_blocks[b].norm2.shift, params["blocks"][b]["ln_2"]["b"])

    gpt.final_norm.scale = assign(gpt.final_norm.scale, params["g"])
    gpt.final_norm.shift = assign(gpt.final_norm.shift, params["b"])
    gpt.out_head.weight = assign(gpt.out_head.weight, params["wte"])

load_weights_into_gpt(gpt, params)
gpt.to(device);`, points: [
      "GPT-2 원본은 **context_length=1024, qkv_bias=True**",
      "`assign`: 크기가 다르면 즉시 오류 → 매핑 실수를 빨리 발견",
      "`np.split(..., 3, axis=-1)`: 합쳐진 Q·K·V 가중치를 3등분",
      "이 함수는 `previous_chapters.py` 에도 포함되어 6·7장에서 import 해서 사용",
    ] },
    { type: "codeout", title: "5.5 사전 훈련된 GPT-2로 텍스트 생성", file: "ch05.ipynb", code:
`torch.manual_seed(123)

token_ids = generate(
    model=gpt,
    idx=text_to_token_ids(
        "Every effort moves you",
        tokenizer).to(device),
    max_new_tokens=25,
    context_size=NEW_CONFIG["context_length"],
    top_k=50,
    temperature=1.5
)

print("출력 텍스트:\\n",
      token_ids_to_text(token_ids, tokenizer))`, out:
`출력 텍스트:
 Every effort moves you as far as the
 hand can go until the end of your turn
 unless something interrupts your
 control flow. As you may observe I`, check: "소설 1편으로 훈련한 모델과 달리 **문법적으로 자연스러운 새 문장**이 나옵니다. 수백억 토큰으로 사전 훈련된 가중치의 힘입니다. 이 모델이 6·7장 미세 튜닝의 출발점입니다." },
    { type: "lab", id: "5-6", title: "GPT-2로 만드는 '문장 자연스러움 측정기'", goal: "사전 훈련된 GPT-2의 혼잡도를 이용해 문장이 얼마나 자연스러운지 점수를 매긴다",
      steps: ["함수 `sentence_ppl(model, text)` 작성: 토큰화 → 입력 `ids[:-1]`, 타깃 `ids[1:]` → cross_entropy → exp", "자연스러운 문장 3개, 단어 순서를 섞은 문장 3개, 문법 오류 문장 3개를 직접 만들기", "GPT-2 124M과 5.2절에서 직접 훈련한 모델 두 개로 혼잡도 계산", "결과를 표로 정리하고 두 모델의 판단 능력 차이 해석", "the-verdict 원문 문장은 직접 훈련한 모델에서 혼잡도가 매우 낮게 나오는지 확인 (암기 증거)"],
      check: ["GPT-2: 자연스러운 문장 < 문법 오류 < 단어 섞기 순으로 혼잡도 증가", "직접 훈련 모델은 일반 문장 판단력이 약함", "원문 문장에서 직접 훈련 모델 혼잡도가 매우 낮음"],
      submit: "함수 코드 + 9문장 × 2모델 결과 표",
      answer: "def sentence_ppl(m, t):\n  ids=torch.tensor(tokenizer.encode(t)).unsqueeze(0).to(device)\n  with torch.no_grad(): logits=m(ids[:, :-1])\n  loss=F.cross_entropy(logits.flatten(0,1), ids[:,1:].flatten())\n  return loss.exp().item()\n문맥 길이 256 모델에는 256토큰 이하 문장만 사용." },
    { type: "trouble", rows: [
      ["`ModuleNotFoundError: No module named 'tensorflow'`", "텐서플로 미설치", "`uv pip install tensorflow`"],
      ["`LLVM ERROR: inconsistency in registered CommandLine options` (훈련 중 커널 종료)", "최신 TensorFlow와 PyTorch가 한 프로세스에서 LLVM 충돌", "`gpt_download` (텐서플로) import **전에** `import torch._dynamo` 실행 — 슬라이드 코드에 반영됨"],
      ["다운로드 중 `HTTPError` / `URLError`", "OpenAI 원본 URL 접속 실패", "재실행, `gpt_download.py` 의 백업 URL 사용"],
      ["`ValueError: 크기가 다릅니다`", "context_length·qkv_bias 설정 불일치", "`context_length=1024`, `qkv_bias=True`"],
      ["`CUDA out of memory`", "GPU 메모리 부족", "batch_size↓, 이전 모델 `del` + `torch.cuda.empty_cache()`"],
      ["CPU 훈련이 너무 느림", "1억 6천만 파라미터 모델", "Colab T4 사용, 또는 n_layers·emb_dim 축소 실험"],
      ["`RuntimeError: Expected all tensors on the same device`", "입력은 CPU, 모델은 GPU", "`text_to_token_ids(...).to(device)`"],
      ["손실이 `nan`", "학습률 과대 또는 데이터 오류", "lr 낮추기, 부록 D 그레이디언트 클리핑"],
    ] },
    { type: "quiz", qs: [
      { q: "손실 10.79일 때 혼잡도와 그 의미는?", a: "exp(10.79)≈48,726. 매 위치에서 약 4만8천 개 후보 사이에서 고르는 것만큼 불확실하다는 뜻" },
      { q: "`cross_entropy` 에 넣기 전에 로짓과 타깃을 `flatten` 하는 이유는?", a: "PyTorch cross_entropy는 (N, C) 로짓과 (N,) 타깃을 기대하므로 배치와 위치 차원을 하나로 합침" },
      { q: "훈련 손실 0.9, 검증 손실 6.3이 의미하는 것은?", a: "심한 과대적합. 훈련 텍스트를 암기했지만 새 텍스트에는 일반화하지 못함" },
      { q: "온도 0.1과 5의 차이를 한 문장으로?", a: "0.1은 분포를 뾰족하게 해 거의 항상 최고 확률 토큰, 5는 평평하게 해 낮은 확률 토큰도 자주 선택" },
      { q: "옵티마이저 상태를 함께 저장해야 하는 경우는?", a: "훈련을 이어서 재개할 때. AdamW의 모멘텀·분산 추정치가 없으면 재개 직후 학습이 불안정" },
      { q: "OpenAI 가중치를 넣을 때 전치(.T)가 필요한 이유는?", a: "원본 Conv1D 가중치는 (in, out) 형태이고 PyTorch nn.Linear weight는 (out, in) 형태이기 때문" },
    ] },
    { type: "summary", items: [
      "크로스 엔트로피 = 정답 토큰 음의 평균 로그 확률, 혼잡도 = exp(손실)",
      "훈련 루프: zero_grad → loss → backward → step, 주기적 평가",
      "작은 데이터 + 큰 모델 → 과대적합 (훈련↓, 검증 정체)",
      "온도: 분포의 뾰족함 조절 / top-k: 상위 k개만 후보",
      "state_dict 저장·로드, 재개 시 옵티마이저 상태도 저장",
      "OpenAI GPT-2 가중치 → 이름 매핑 + 전치 + 가중치 묶기",
    ], next: "6장에서는 사전 훈련된 GPT-2에 분류 헤드를 붙여 SMS 스팸 분류기로 미세 튜닝합니다." },
    { type: "homework", items: [
      { h: "학습률 스케줄러", t: ["보너스 `Chapter05/04_learning_rate_schedulers` 실행", "부록 D 예습"] },
      { h: "구텐베르크 사전 훈련", t: ["보너스 `03_bonus_pretraining_on_gutenberg` README 정독", "소설 10편으로 데이터를 늘려 과대적합이 줄어드는지 실험"] },
      { h: "GPT → Llama", t: ["`07_gpt_to_llama` 노트북에서 RMSNorm, RoPE, SwiGLU가 GPT-2와 어떻게 다른지 표로 정리"] },
    ] },
    { type: "credits" },
  ],
};
