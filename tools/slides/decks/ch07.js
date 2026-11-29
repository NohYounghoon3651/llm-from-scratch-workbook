module.exports = {
  title: "7장 지시를 따르도록 미세 튜닝하기", short: "7장 지시 미세 튜닝",
  slides: [
    { type: "cover", kicker: "CHAPTER 7 · 실습 워크북", title: "지시를 따르도록\n미세 튜닝하기", subtitle: "지시-응답 데이터 1,100개로 GPT-2 medium(355M)을 지도 미세 튜닝하고, 응답을 추출해 Llama 3로 자동 채점합니다", meta: "교재: 7장 (7.1~7.9)  |  노트북: Chapter07/01_main-chapter-code/ch07.ipynb  |  소요: 8시간 (4회차)  |  GPU 강력 권장 (Colab T4)", chips: ["지시 데이터", "프롬프트 포맷", "collate 함수", "SFT", "LLM 평가"], hi: 3 },
    { type: "cards", title: "학습 목표", tag: { text: "목표", kind: "concept" }, cards: [
      { h: "지시 데이터와 포맷", t: "instruction·input·output 데이터를 **Alpaca 스타일 프롬프트**로 변환한다" },
      { h: "효율적 배치 구성", t: "배치별 패딩, 타깃 이동, `-100` 마스킹을 하는 **커스텀 collate 함수**를 구현한다" },
      { h: "지도 미세 튜닝 (SFT)", t: "GPT-2 355M을 2 에포크 미세 튜닝하고 응답을 추출·저장한다" },
      { h: "LLM으로 평가", t: "Ollama + Llama 3를 심사관으로 써서 0~100점 자동 채점을 한다" },
    ] },
    { type: "steps", title: "지시 미세 튜닝 3단계", steps: [
      { h: "1단계: 데이터셋 준비", t: ["다운로드·포맷팅 (7.2)", "배치 구성 (7.3)", "데이터 로더 (7.4)"] },
      { h: "2단계: 미세 튜닝", t: ["사전 훈련 모델 로드 (7.5)", "지시 데이터로 훈련 (7.6)", "응답 추출·저장 (7.7)"] },
      { h: "3단계: 평가", t: ["Ollama 설치·실행", "Llama 3로 채점 (7.8)", "결론과 다음 단계 (7.9)"] },
    ], foot: "6장과 달리 출력층을 바꾸지 않습니다. 모델은 여전히 '다음 토큰 예측'을 하며, 데이터의 형식이 '지시 → 응답'으로 바뀔 뿐입니다." },
    { type: "code", lang: "bash", title: "실습 준비 (로컬 GPU / Colab)", code:
`(.venv) $ mkdir -p ~/llm/my-labs/ch07 && cd ~/llm/my-labs/ch07
(.venv) $ SRC=~/llm/llm-from-scratch-workbook/Chapter07/01_main-chapter-code
(.venv) $ cp $SRC/ch07.ipynb $SRC/previous_chapters.py $SRC/gpt_download.py .
(.venv) $ cp $SRC/instruction-data.json .
(.venv) $ ln -s ~/llm/my-labs/ch05/gpt2 gpt2      # 124M 재사용, 355M은 새로 받음

# GPU 메모리 확인 (355M 미세 튜닝: 약 6~8GB 이상 권장)
(.venv) $ nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv

# 7.8절 평가용 (로컬에서만): Ollama 설치
$ curl -fsSL https://ollama.com/install.sh | sh
$ ollama --version`, points: [
      "**GPU 메모리가 부족하거나 CPU뿐이면** `CHOOSE_MODEL = \"gpt2-small (124M)\"` 로 바꿔 진행 (품질은 낮아짐)",
      "355M 가중치 다운로드 약 **1.4GB** → 수업 전에 미리 받기",
      "Colab에서는 7.8절 Ollama 대신 실습 7-4의 사람 평가로 대체 가능",
      "Ollama의 llama3(8B) 모델은 약 4.7GB, RAM 16GB 이상 권장",
    ] },

    { type: "section", num: "1", title: "지시 데이터셋 준비", desc: "7.1 ~ 7.2절 · 지시 미세 튜닝의 개념, 데이터 형식, 프롬프트 스타일" },
    { type: "bullets", title: "7.1 지시 미세 튜닝이란", lead: "사전 훈련된 LLM은 문장을 '이어 쓰기'만 합니다. 질문을 하면 질문을 반복하기도 합니다(6.4절). **지시-응답 쌍**으로 학습시키면 지시를 이해하고 답하는 모델이 됩니다.", bullets: [
      "**지도 미세 튜닝(SFT, Supervised Fine-Tuning)** 이라고도 부름",
      "데이터: (지시, 선택적 입력, 기대 응답) 쌍 1,100개 — 맞춤법 교정, 반의어, 능동→수동, 사실 질문 등",
      "모델 구조와 손실 함수는 5장 사전 훈련과 **완전히 동일**",
      "차이는 데이터 형식: 프롬프트 템플릿으로 감싼 텍스트",
      "챗GPT 같은 대화형 모델도 이 단계를 거친 뒤 선호도 튜닝(RLHF/DPO)을 추가",
    ], side: { title: "같은 질문, 다른 모델", dark: true, text: ["사전 훈련 GPT-2:", "`Convert ... to passive: 'The chef cooks...'` → 지시를 반복", "지시 튜닝 GPT-2:", "→ `The meal is cooked every day by the chef.`"] } },
    { type: "codeout", title: "7.2 데이터 다운로드와 샘플 확인", file: "ch07.ipynb", code:
`import json, os, urllib

def download_and_load_file(file_path, url):
    if not os.path.exists(file_path):
        with urllib.request.urlopen(url) as response:
            text_data = response.read().decode("utf-8")
        with open(file_path, "w", encoding="utf-8") as file:
            file.write(text_data)
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    return data

file_path = "instruction-data.json"
url = ("https://raw.githubusercontent.com/rasbt/LLMs-from-scratch"
       "/main/ch07/01_main-chapter-code/instruction-data.json")
data = download_and_load_file(file_path, url)
print("샘플 개수:", len(data))
print("샘플 예시:\\n", data[50])
print("다른 샘플:\\n", data[999])`, out:
`샘플 개수: 1100

샘플 예시:
 {'instruction': 'Identify the correct
   spelling of the following word.',
  'input': 'Ocassion',
  'output': "The correct spelling is
   'Occasion.'"}

다른 샘플:
 {'instruction': "What is an antonym
   of 'complicated'?",
  'input': '',
  'output': "An antonym of
   'complicated' is 'simple'."}`, split: 7.0, check: "`input` 이 **빈 문자열**인 샘플도 있습니다. 프롬프트를 만들 때 입력 섹션을 넣을지 말지 분기해야 합니다." },
    { type: "codeout", title: "7.2 Alpaca 스타일 프롬프트 포맷", file: "ch07.ipynb", code:
`def format_input(entry):
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\\n\\n### Instruction:\\n{entry['instruction']}"
    )
    input_text = (f"\\n\\n### Input:\\n{entry['input']}"
                  if entry["input"] else "")
    return instruction_text + input_text

model_input = format_input(data[50])
desired_response = f"\\n\\n### Response:\\n{data[50]['output']}"
print(model_input + desired_response)`, out:
`Below is an instruction that describes a
task. Write a response that appropriately
completes the request.

### Instruction:
Identify the correct spelling of the
following word.

### Input:
Ocassion

### Response:
The correct spelling is 'Occasion.'`, split: 7.0, check: "스탠퍼드 Alpaca 프로젝트에서 쓴 템플릿입니다. Phi-3 스타일(`<|user|>`, `<|assistant|>`)처럼 더 짧은 템플릿도 있습니다. 템플릿은 **훈련과 추론에서 반드시 같아야** 합니다." },
    { type: "codeout", title: "7.2 85 / 5 / 10 분할", file: "ch07.ipynb", code:
`train_portion = int(len(data) * 0.85)  # 훈련 85%
test_portion = int(len(data) * 0.1)    # 테스트 10%
val_portion = len(data) - train_portion - test_portion  # 검증 5%

train_data = data[:train_portion]
test_data = data[train_portion:train_portion + test_portion]
val_data = data[train_portion + test_portion:]

print("훈련 세트 길이:", len(train_data))
print("검증 세트 길이:", len(val_data))
print("테스트 세트 길이:", len(test_data))`, out:
`훈련 세트 길이: 935
검증 세트 길이: 55
테스트 세트 길이: 110`, check: "이 데이터는 이미 섞여 있어 앞에서부터 잘라도 됩니다. 일반적인 데이터라면 먼저 `random.shuffle` (시드 고정) 하세요." },
    { type: "lab", id: "7-1", title: "나만의 지시 데이터 만들기", goal: "지시 데이터의 구조를 익히고, 7.7절에서 내 모델을 테스트할 개인 평가 세트를 만든다",
      steps: ["관심 분야(전공 과목, 취미 등)에서 지시-응답 쌍 **10개**를 영어로 작성 (input 있는 것 5개, 없는 것 5개)", "`my-instructions.json` 으로 저장 (원본과 같은 키: instruction, input, output)", "`format_input` 으로 변환한 프롬프트를 출력해 형식 확인", "tiktoken으로 각 샘플의 전체 토큰 수를 계산하고 원본 데이터의 토큰 수 분포(최소·평균·최대)와 비교", "원본 1,100개 중 **작업 유형**을 10가지로 분류해 보고 대략적 비율 추정 (무작위 50개 샘플 기준)"],
      check: ["JSON 파일이 `json.load` 로 정상 로드", "input 유무 분기가 프롬프트에 올바르게 반영", "토큰 수 비교 표", "작업 유형 분류표"],
      submit: "`my-instructions.json` + 분석 노트북",
      answer: "작업 유형 예: 맞춤법, 반의어/동의어, 능동↔수동, 문장 재작성(비유), 분류, 번역, 사실 질문, 단위 변환, 요약, 정의. 원본 샘플은 대부분 100토큰 이하. 개인 세트는 7.7절 이후 모델 응답 비교에 사용." },

    { type: "section", num: "2", title: "훈련 배치 만들기", desc: "7.3 ~ 7.4절 · InstructionDataset, 커스텀 collate 함수, -100 마스킹" },
    { type: "code", title: "7.3 InstructionDataset", file: "ch07.ipynb", code:
`import torch
from torch.utils.data import Dataset

class InstructionDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data
        # 텍스트 토큰화
        self.encoded_texts = []
        for entry in data:
            instruction_plus_input = format_input(entry)
            response_text = f"\\n\\n### Response:\\n{entry['output']}"
            full_text = instruction_plus_input + response_text
            self.encoded_texts.append(tokenizer.encode(full_text))

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)

import tiktoken
tokenizer = tiktoken.get_encoding("gpt2")
print(tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"}))
# [50256]`, points: [
      "프롬프트 + 응답 전체를 하나의 텍스트로 토큰화",
      "`__getitem__` 이 **길이가 제각각인 파이썬 리스트**를 반환 (6장처럼 미리 패딩하지 않음)",
      "패딩과 타깃 생성은 배치를 만드는 순간 **collate 함수**가 담당",
      "패딩 토큰은 6장과 같은 50256",
    ] },
    { type: "steps", title: "커스텀 collate 함수의 3단계 진화", steps: [
      { h: "draft_1: 배치별 패딩", t: ["배치 안 최장 길이 +1 까지 50256으로 채움", "전체 데이터 최장 길이에 맞추지 않아 효율적"] },
      { h: "draft_2: 타깃 생성", t: ["입력 = `padded[:-1]`", "타깃 = `padded[1:]`", "한 칸 이동 (5장과 동일)"] },
      { h: "최종: -100 마스킹", t: ["타깃의 패딩 중 **첫 번째 50256만 남기고** 나머지를 -100으로", "선택: `allowed_max_length` 로 자르기"] },
    ], foot: "첫 번째 50256을 남기는 이유: 모델이 '응답이 끝나면 <|endoftext|> 를 출력한다'는 것을 배워야 생성을 멈출 수 있기 때문입니다." },
    { type: "code", title: "7.3 custom_collate_fn (최종)", file: "ch07.ipynb", code:
`def custom_collate_fn(
    batch,
    pad_token_id=50256,
    ignore_index=-100,
    allowed_max_length=None,
    device="cpu"
):
    # 배치에서 가장 긴 시퀀스 찾기
    batch_max_length = max(len(item)+1 for item in batch)

    inputs_lst, targets_lst = [], []
    for item in batch:
        new_item = item.copy()
        new_item += [pad_token_id]       # <|endoftext|> 토큰 추가
        padded = (new_item + [pad_token_id] * (batch_max_length - len(new_item)))
        inputs = torch.tensor(padded[:-1])  # 입력을 위해 마지막 토큰 자르기
        targets = torch.tensor(padded[1:])  # 목표를 위해 오른쪽으로 +1 이동

        # 타깃에서 첫 번째 패딩 토큰을 제외한 모든 패딩 토큰을 ignore_index로 바꾸기
        mask = targets == pad_token_id
        indices = torch.nonzero(mask).squeeze()
        if indices.numel() > 1:
            targets[indices[1:]] = ignore_index

        # 최대 시퀀스 길이로 자르기 (선택 사항)
        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]

        inputs_lst.append(inputs)
        targets_lst.append(targets)

    inputs_tensor = torch.stack(inputs_lst).to(device)
    targets_tensor = torch.stack(targets_lst).to(device)
    return inputs_tensor, targets_tensor`, points: [
      "`item.copy()`: 원본 데이터셋 리스트를 수정하지 않도록",
      "`torch.nonzero(mask)`: 50256 위치 인덱스",
      "`indices[1:]`: 첫 번째를 뺀 나머지 → -100",
      "`device` 인자: collate 단계에서 바로 GPU로 옮겨 훈련 루프를 단순화",
      "`allowed_max_length=1024`: GPT-2 문맥 길이 초과 방지",
    ] },
    { type: "codeout", title: "7.3 collate 결과를 장난감 배치로 확인", file: "ch07.ipynb", code:
`inputs_1 = [0, 1, 2, 3, 4]
inputs_2 = [5, 6]
inputs_3 = [7, 8, 9]
batch = (inputs_1, inputs_2, inputs_3)

# 앞 슬라이드의 custom_collate_fn 으로 확인
inputs, targets = custom_collate_fn(batch)
print(inputs)
print(targets)`, out:
`inputs:
tensor([[    0,     1,     2,     3,     4],
        [    5,     6, 50256, 50256, 50256],
        [    7,     8,     9, 50256, 50256]])
targets:
tensor([[    1,     2,     3,     4, 50256],
        [    6, 50256,  -100,  -100,  -100],
        [    8,     9, 50256,  -100,  -100]])`, split: 5.0, check: "타깃 각 행에서 **첫 번째 50256은 남고** 그 뒤는 -100입니다. 가장 긴 샘플(첫 행)도 마지막에 50256이 붙어 '끝'을 학습합니다." },
    { type: "codeout", title: "7.3 -100은 손실 계산에서 어떻게 무시될까", file: "ch07.ipynb", code:
`logits_1 = torch.tensor(
    [[-1.0, 1.0],   # 첫 번째 훈련 샘플
     [-0.5, 1.5]])  # 두 번째 훈련 샘플
targets_1 = torch.tensor([0, 1])
loss_1 = torch.nn.functional.cross_entropy(logits_1, targets_1)
print(loss_1)

logits_2 = torch.tensor(
    [[-1.0, 1.0],
     [-0.5, 1.5],
     [-0.5, 1.5]])  # 새로운 세 번째 훈련 샘플
targets_2 = torch.tensor([0, 1, 1])
print(torch.nn.functional.cross_entropy(logits_2, targets_2))

targets_3 = torch.tensor([0, 1, -100])
loss_3 = torch.nn.functional.cross_entropy(logits_2, targets_3)
print(loss_3)
print("loss_1 == loss_3:", loss_1 == loss_3)`, out:
`tensor(1.1269)

tensor(0.7936)

tensor(1.1269)
loss_1 == loss_3: tensor(True)`, check: "PyTorch `cross_entropy` 의 기본값 `ignore_index=-100` 덕분에 타깃이 -100인 위치는 **손실 평균에서 완전히 제외**됩니다. 패딩이 손실을 왜곡하지 않습니다." },
    { type: "fill", id: "7-2", title: "collate 함수 핵심 줄 채우기", desc: "직접 빈칸을 채운 뒤 `[[0,1,2,3,4],[5,6],[7,8,9]]` 배치로 슬라이드의 기대 출력과 비교하세요.", code:
`def my_collate(batch, pad_id=50256, ignore=-100):
    L = max(len(item) + ____ for item in batch)          # (A)
    xs, ys = [], []
    for item in batch:
        seq = item.copy() + [pad_id]
        seq = seq + [pad_id] * (L - len(seq))
        x = torch.tensor(seq[____])                       # (B) 입력
        y = torch.tensor(seq[____])                       # (C) 타깃
        pad_pos = torch.nonzero(y == pad_id).squeeze()
        if pad_pos.numel() > ____:                        # (D)
            y[pad_pos[____]] = ignore                     # (E)
        xs.append(x); ys.append(y)
    return torch.stack(xs), torch.stack(ys)

x, y = my_collate([[0,1,2,3,4], [5,6], [7,8,9]])
print(x); print(y)
# 추가: 응답 부분만 학습시키려면 어디를 -100으로 바꿔야 할까?`, hints: ["(A) 끝 토큰 하나를 붙일 자리", "(B) 마지막 원소 제외", "(C) 첫 원소 제외 (한 칸 이동)", "(D) 패딩이 2개 이상일 때만", "(E) 첫 번째를 뺀 나머지", "추가 질문은 토론용: 프롬프트(지시) 토큰 위치의 타깃도 -100으로 바꾸는 '지시 마스킹' 기법"],
      answer: "(A) 1  (B) :-1  (C) 1:  (D) 1  (E) 1:\n추가: 프롬프트 길이 P를 알면 y[:P-1] = -100 으로 지시 부분의 손실을 제외(응답만 학습). 데이터가 적을 때 효과가 있다는 연구와 없다는 연구가 모두 있어 실험 대상." },
    { type: "codeout", title: "7.4 데이터 로더 생성", file: "ch07.ipynb", code:
`device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("장치:", device)

from functools import partial
customized_collate_fn = partial(
    custom_collate_fn, device=device, allowed_max_length=1024)

from torch.utils.data import DataLoader
num_workers = 0
batch_size = 8
torch.manual_seed(123)

train_dataset = InstructionDataset(train_data, tokenizer)
train_loader = DataLoader(train_dataset, batch_size=batch_size,
    collate_fn=customized_collate_fn, shuffle=True,
    drop_last=True, num_workers=num_workers)
val_dataset = InstructionDataset(val_data, tokenizer)
val_loader = DataLoader(val_dataset, batch_size=batch_size,
    collate_fn=customized_collate_fn, shuffle=False,
    drop_last=False, num_workers=num_workers)
test_dataset = InstructionDataset(test_data, tokenizer)
test_loader = DataLoader(test_dataset, batch_size=batch_size,
    collate_fn=customized_collate_fn, shuffle=False,
    drop_last=False, num_workers=num_workers)

print("훈련 데이터 로더:")
for inputs, targets in train_loader:
    print(inputs.shape, targets.shape)`, out:
`장치: cuda

훈련 데이터 로더:
torch.Size([8, 61]) torch.Size([8, 61])
torch.Size([8, 76]) torch.Size([8, 76])
torch.Size([8, 73]) torch.Size([8, 73])
torch.Size([8, 68]) torch.Size([8, 68])
...
torch.Size([8, 91]) torch.Size([8, 91])
...

→ 배치마다 길이가 다름!`, check: "`functools.partial` 로 `device`, `allowed_max_length` 를 미리 채운 함수를 `collate_fn` 에 전달합니다. 배치별 패딩이라 6장처럼 모든 샘플을 최장 길이에 맞추는 낭비가 없습니다." },

    { type: "section", num: "3", title: "사전 훈련된 LLM 로드와 미세 튜닝", desc: "7.5 ~ 7.6절 · GPT-2 medium 355M, 2 에포크 SFT" },
    { type: "codeout", title: "7.5 GPT-2 medium (355M) 로드", file: "ch07.ipynb", code:
`import torch._dynamo   # TensorFlow 보다 먼저 로드 (최신 버전 조합의 LLVM 충돌 방지)
from gpt_download import download_and_load_gpt2
from previous_chapters import GPTModel, load_weights_into_gpt

BASE_CONFIG = {"vocab_size": 50257, "context_length": 1024,
               "drop_rate": 0.0, "qkv_bias": True}
model_configs = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
}
CHOOSE_MODEL = "gpt2-medium (355M)"   # 자원 부족 시 small
BASE_CONFIG.update(model_configs[CHOOSE_MODEL])
model_size = CHOOSE_MODEL.split(" ")[-1].lstrip("(").rstrip(")")
settings, params = download_and_load_gpt2(model_size=model_size, models_dir="gpt2")
model = GPTModel(BASE_CONFIG)
load_weights_into_gpt(model, params)
model.eval()

from previous_chapters import generate, text_to_token_ids, token_ids_to_text
torch.manual_seed(123)
input_text = format_input(val_data[0])
token_ids = generate(model=model, idx=text_to_token_ids(input_text, tokenizer),
    max_new_tokens=35, context_size=BASE_CONFIG["context_length"], eos_id=50256)
generated_text = token_ids_to_text(token_ids, tokenizer)
response_text = generated_text[len(input_text):].replace("### Response:", "").strip()
print(response_text)`, out:
`model.ckpt.data-00000-of-00001:
  1.42G (수 분 소요)

[미세 튜닝 전 응답]
The chef cooks the meal every day.

### Instruction:

Convert the active sentence to
passive: 'The chef cooks the`, split: 8.0, check: "124M은 지시 미세 튜닝 후에도 품질이 아쉬워 355M을 씁니다. 튜닝 전에는 **지시를 반복할 뿐** 답하지 못합니다. 응답 추출: 생성 텍스트에서 프롬프트 길이만큼 잘라냅니다." },
    { type: "codeout", title: "7.6 미세 튜닝 실행 (2 에포크)", file: "ch07.ipynb", code:
`from previous_chapters import calc_loss_loader, train_model_simple

model.to(device)
torch.manual_seed(123)
with torch.no_grad():
    train_loss = calc_loss_loader(train_loader, model, device, num_batches=5)
    val_loss = calc_loss_loader(val_loader, model, device, num_batches=5)
print("훈련 손실:", train_loss)
print("검증 손실:", val_loss)

import time
start_time = time.time()
torch.manual_seed(123)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.00005, weight_decay=0.1)
num_epochs = 2
train_losses, val_losses, tokens_seen = train_model_simple(
    model, train_loader, val_loader, optimizer, device,
    num_epochs=num_epochs, eval_freq=5, eval_iter=5,
    start_context=format_input(val_data[0]), tokenizer=tokenizer)
print(f"훈련 소요 시간: {(time.time() - start_time) / 60:.2f}분")`, out:
`훈련 손실: 3.826
검증 손실: 3.762

Ep 1 (Step 000000): Train 2.637, Val 2.626
Ep 1 (Step 000005): Train 1.174, Val 1.103
...
Ep 1 (Step 000115): Train 0.522, Val 0.666
Ep 2 (Step 000200): Train 0.313, Val 0.631
...
Ep 2 (Step 000230): Train 0.297, Val 0.659

... ### Response: The meal is cooked
every day by the chef.<|endoftext|>

훈련 소요 시간: 0.94분 (A100 기준)
→ T4 약 5분, CPU 수십 분~1시간+`, split: 7.4, check: "5장 `train_model_simple` 을 **수정 없이 재사용**합니다. 모든 파라미터를 학습하므로(동결 없음) GPU 메모리가 많이 필요합니다. 출력에 `<|endoftext|>` 가 나와 생성 종료를 학습했음을 확인하세요." },
    { type: "bullets", title: "7.6 손실 곡선 해석과 자원 관리", lead: "손실이 첫 에포크에서 급감하고 두 번째 에포크에서 완만해집니다. 검증 손실은 약 0.63에서 바닥을 찍습니다.", bullets: [
      "초기 손실 3.8 → 2 에포크 후 훈련 0.3, 검증 0.65 수준",
      "에포크를 더 늘리면 검증 손실이 다시 오르기 시작 (과대적합)",
      "355M 모델 전체 미세 튜닝 메모리: 가중치 1.4GB + 그레이디언트 1.4GB + AdamW 상태 2.8GB + 활성화 → **GPU 6~8GB 이상**",
      "메모리 부족 대응: batch_size 4 → 2, `allowed_max_length` 축소, 124M 모델 사용",
      "더 적극적인 방법: 부록 E의 **LoRA** (학습 파라미터 1~2%만)",
    ], side: { title: "Colab T4 팁", text: ["런타임 유형 T4 GPU 확인", "훈련 후 즉시 `torch.save` 로 드라이브에 저장", "세션이 끊겨도 7.7절부터 이어서 진행 가능"] } },
    { type: "lab", id: "7-3", title: "모델 크기와 데이터 양의 효과", goal: "GPT-2 small/medium, 훈련 데이터 양에 따라 손실과 응답 품질이 어떻게 달라지는지 비교한다",
      steps: ["설정 1: 124M + 전체 훈련 데이터 935개, 2 에포크", "설정 2: 355M + 전체 데이터 (교재 설정)", "설정 3: 355M + 훈련 데이터 **200개**만 사용", "각 설정의 최종 검증 손실, 훈련 시간, GPU 최대 메모리(`torch.cuda.max_memory_allocated()`) 기록", "테스트 샘플 5개에 대한 세 모델의 응답을 나란히 표로 비교", "자원이 부족한 학생은 설정 1만 수행하고 2·3은 교수 제공 결과로 분석"],
      check: ["설정별 검증 손실·시간·메모리 표", "응답 비교표 (5문항)", "모델 크기 vs 데이터 양 중 무엇이 더 중요했는지 의견"],
      submit: "비교 보고서",
      answer: "일반적으로 355M이 사실 질문 정확도·문법 모두 우세. 데이터 200개는 형식(### Response 후 답하고 종료)은 배우지만 내용 정확도가 떨어짐. torch.cuda.reset_peak_memory_stats() 후 측정." },

    { type: "section", num: "4", title: "응답 추출과 저장", desc: "7.7절 · 테스트 세트 응답 생성, JSON 저장, 모델 저장" },
    { type: "codeout", title: "7.7 테스트 세트 응답 확인", file: "ch07.ipynb", code:
`torch.manual_seed(123)
for entry in test_data[:3]:
    input_text = format_input(entry)
    token_ids = generate(
        model=model,
        idx=text_to_token_ids(input_text, tokenizer).to(device),
        max_new_tokens=256,
        context_size=BASE_CONFIG["context_length"],
        eos_id=50256)
    generated_text = token_ids_to_text(token_ids, tokenizer)
    response_text = (generated_text[len(input_text):]
        .replace("### Response:", "").strip())
    print(input_text)
    print(f"\\n올바른 응답:\\n>> {entry['output']}")
    print(f"\\n모델 응답:\\n>> {response_text.strip()}")
    print("-------------------------------------")`, out:
`### Instruction: Rewrite the sentence
using a simile.
### Input: The car is very fast.
올바른 응답: The car is as fast as lightning.
모델 응답:   The car is as fast as a bullet.
------------------------------------
### Instruction: What type of cloud is
typically associated with thunderstorms?
올바른 응답: ... cumulonimbus.
모델 응답:   ... a cumulus cloud.   ← 오답
------------------------------------
### Instruction: Name the author of
'Pride and Prejudice'.
올바른 응답: Jane Austen.
모델 응답:   The author of 'Pride and
             Prejudice' is Jane Austen.`, split: 6.4, check: "정답과 **표현이 다르지만 맞는 답**(bullet, 완전한 문장)과 **그럴듯하지만 틀린 답**(cumulus)이 섞여 있습니다. 그래서 단순 문자열 비교로는 평가할 수 없습니다 → 7.8절." },
    { type: "code", title: "7.7 전체 응답 저장과 모델 저장", file: "ch07.ipynb", code:
`from tqdm import tqdm

for i, entry in tqdm(enumerate(test_data), total=len(test_data)):
    input_text = format_input(entry)
    token_ids = generate(
        model=model,
        idx=text_to_token_ids(input_text, tokenizer).to(device),
        max_new_tokens=256,
        context_size=BASE_CONFIG["context_length"],
        eos_id=50256
    )
    generated_text = token_ids_to_text(token_ids, tokenizer)
    response_text = generated_text[len(input_text):].replace("### Response:", "").strip()
    test_data[i]["model_response"] = response_text

with open("instruction-data-with-response.json", "w") as file:
    json.dump(test_data, file, indent=4)  # 미려한 출력을 위해 "indent" 사용

import re
file_name = f"{re.sub(r'[ ()]', '', CHOOSE_MODEL) }-sft.pth"
torch.save(model.state_dict(), file_name)
print(f"모델이 {file_name}에 저장되었습니다.")
# 모델이 gpt2-medium355M-sft.pth에 저장되었습니다.

# 로드 방법:
# model.load_state_dict(torch.load("gpt2-medium355M-sft.pth"))`, points: [
      "테스트 110개 생성: GPU 1~2분, CPU 수십 분",
      "각 항목에 `model_response` 키를 추가해 JSON 저장 → 7.8절 평가 입력",
      "SFT 모델 파일 약 1.4GB → Colab은 드라이브에 저장",
      "응답 JSON만 있으면 노트북을 재시작해도 평가 가능",
    ] },
    { type: "lab", id: "7-4", title: "사람이 먼저 채점하기 (평가 기준표)", goal: "LLM 자동 채점 전에 직접 채점 기준을 세우고 사람 점수를 만든다",
      steps: ["저장한 응답 JSON에서 무작위 15개 선택 (시드 고정)", "0~100점 **채점 기준표(루브릭)** 작성: 정확성 60, 지시 준수 25, 표현 15 등 본인 기준", "15개 응답을 직접 채점해 `human_score` 키로 저장", "실습 7-1의 개인 지시 10개에 대해서도 모델 응답을 생성하고 채점", "가장 점수가 낮은 3개 응답의 실패 원인을 유형화 (사실 오류, 지시 무시, 반복, 미종료 등)"],
      check: ["루브릭 문서", "25개 사람 점수", "실패 유형 분석"],
      submit: "루브릭 + 점수 JSON + 분석",
      answer: "7.8절 Llama 3 점수와 사람 점수의 상관계수(scipy.stats.pearsonr 또는 numpy corrcoef)를 계산하게 하면 'LLM 평가자 신뢰도' 토론으로 이어집니다." },

    { type: "section", num: "5", title: "LLM으로 평가하기", desc: "7.8절 · Ollama 설치, Llama 3 심사관, 평균 점수" },
    { type: "code", lang: "bash", title: "7.8 Ollama 설치와 실행 (WSL2 Ubuntu)", code:
`# 1) 설치 (한 번만)
$ curl -fsSL https://ollama.com/install.sh | sh

# 2) 서버 실행 (터미널 하나를 계속 열어 둠)
$ ollama serve
#   이미 실행 중이라는 메시지가 나오면 서비스로 실행 중인 것 → 다음 단계로

# 3) 다른 터미널에서 모델 다운로드 및 테스트 (약 4.7GB)
$ ollama pull llama3
$ ollama run llama3 "What do Llamas eat?"   # 답을 출력하고 바로 종료
$ ollama run llama3                         # 대화 모드 (종료: /bye 입력)

# 4) REST API 확인 (노트북이 이 주소를 사용)
$ curl http://localhost:11434/api/tags

# 메모리가 부족하면 더 작은 모델로 대체 (평가 품질은 낮아짐)
$ ollama pull llama3.2      # 3B`, points: [
      "Ollama: 로컬에서 LLM을 실행해 주는 앱 (llama.cpp 기반)",
      "평가 노트북은 `http://localhost:11434/api/chat` 으로 요청",
      "노트북이 `psutil` 로 ollama 프로세스 실행 여부를 먼저 확인",
      "GPU가 있으면 자동으로 사용, 없으면 CPU로 느리게 동작",
      "llama3 8B 기준 RAM 8GB 이상 여유 필요",
    ] },
    { type: "code", title: "7.8 query_model: Ollama REST API 호출", file: "ch07.ipynb", code:
`import urllib.request, json

def query_model(prompt, model="llama3", url="http://localhost:11434/api/chat"):
    # 데이터 페이로드를 딕셔너리로 생성
    data = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "options": {     # 아래 설정은 결정론적인 응답에 필요합니다.
            "seed": 123,
            "temperature": 0,
            "num_ctx": 2048
        }
    }
    payload = json.dumps(data).encode("utf-8")
    request = urllib.request.Request(url, data=payload, method="POST")
    request.add_header("Content-Type", "application/json")

    # 요청을 보내고 응답을 받음 (스트리밍: 한 줄씩 JSON)
    response_data = ""
    with urllib.request.urlopen(request) as response:
        while True:
            line = response.readline().decode("utf-8")
            if not line:
                break
            response_json = json.loads(line)
            response_data += response_json["message"]["content"]
    return response_data

result = query_model("What do Llamas eat?", "llama3")
print(result)
# Llamas are herbivores, which means they primarily feed on plant-based foods. ...`, points: [
      "`temperature: 0`, `seed: 123`: 같은 입력에 같은 점수 → 재현 가능한 평가",
      "`num_ctx`: 평가 프롬프트를 담을 문맥 길이",
      "응답이 **스트리밍** (여러 줄 JSON)으로 오므로 한 줄씩 이어 붙임",
      "외부 라이브러리 없이 표준 `urllib` 만 사용",
    ] },
    { type: "codeout", title: "7.8 채점 프롬프트와 평균 점수", file: "ch07.ipynb", code:
`def generate_model_scores(json_data, json_key, model="llama3"):
    scores = []
    for entry in tqdm(json_data, desc="점수 입력"):
        prompt = (
            f"Given the input \`{format_input(entry)}\` "
            f"and correct output \`{entry['output']}\`, "
            f"score the model response \`{entry[json_key]}\`"
            f" on a scale from 0 to 100, where 100 is the best score. "
            f"Respond with the integer number only."
        )
        score = query_model(prompt, model)
        try:
            scores.append(int(score))
        except ValueError:
            print(f"점수로 변환할 수 없습니다: {score}")
            continue
    return scores

scores = generate_model_scores(test_data, "model_response")
print(f"평가 횟수: {len(test_data)}개 중 {len(scores)}개")
print(f"평균 점수: {sum(scores)/len(scores):.2f}")`, out:
`[이유를 설명하게 한 경우]
bullet 비유 → 85점
cumulus 오답 → 40점

[숫자만 출력하게 한 경우]
점수 입력: 100%|████| 110/110
          [09:22, 5.12s/it]
평가 횟수: 110개 중 110개
평균 점수: 50.19`, split: 7.6, check: "평균 약 50점은 Llama 3 기준 '절반쯤 만족' 수준입니다. 실행 환경(Ollama·모델 버전)에 따라 수치가 다를 수 있습니다. '숫자만 출력' 지시를 빼면 설명 문장이 붙어 `int()` 변환이 실패합니다." },
    { type: "lab", id: "7-5", title: "LLM 심사관 신뢰도 검증", goal: "LLM 자동 채점이 사람 채점과 얼마나 일치하는지 측정하고 채점 프롬프트를 개선한다",
      steps: ["실습 7-4의 15개 샘플을 기본 프롬프트로 Llama 3 채점", "사람 점수와의 **상관계수**와 평균 절대 차이 계산", "채점 프롬프트에 본인 루브릭(정확성/지시 준수/표현 비중)을 넣은 개선 버전 작성", "개선 프롬프트로 다시 채점해 상관계수 변화 확인", "같은 프롬프트를 temperature 0.7로 3번 돌려 점수 분산 확인 → 결정적 설정의 필요성 토론", "(선택) 미세 튜닝 **전** 355M 모델 응답도 채점해 SFT 효과를 점수로 확인"],
      check: ["상관계수 2개 (기본/개선)", "점수 분산 표", "SFT 전후 평균 점수 비교 (선택)"],
      submit: "평가 노트북 + 결론 5줄",
      answer: "LLM 심사관은 길고 자신감 있는 문장에 후한 경향(장황함 편향), 정답 표현과 다르지만 맞는 답에 박한 경향이 있음. 루브릭 명시가 상관을 높이는 경우가 많음. SFT 전 모델은 지시를 반복하므로 매우 낮은 점수." },
    { type: "lab", id: "7-6", title: "나만의 미니 챗봇 CLI", goal: "미세 튜닝한 모델을 불러와 터미널에서 지시를 입력하면 응답하는 대화형 프로그램을 만든다",
      steps: ["`chat.py` 작성: GPTModel(355M 설정) 생성 → `gpt2-medium355M-sft.pth` 로드 → `model.eval()`", "`while True:` 루프에서 지시 입력 (빈 줄이면 종료), 선택적으로 `Input:` 도 입력받기", "`format_input` → `generate(..., top_k=None, temperature=0.0, eos_id=50256)` → 응답 추출 후 출력", "`--temperature`, `--top_k` 명령행 옵션 추가해 디코딩 전략 실험", "응답 생성 시간을 함께 출력 (CPU/GPU 비교)", "보너스 `Chapter07/06_user_interface` (Chainlit) 웹 UI 실행과 비교"],
      check: ["CLI에서 5개 이상 지시 대화 성공", "옵션으로 디코딩 전략 변경 가능", "응답 시간 출력"],
      submit: "`chat.py` + 대화 캡처",
      answer: "주의: 가중치 파일만 있으면 GPT-2 원본 체크포인트 다운로드 없이 동작. CPU에서도 355M 추론은 응답당 수 초~수십 초 수준. 프롬프트 템플릿은 훈련과 동일하게 유지." },
    { type: "bullets", title: "7.9 결론: 다음 단계는?", lead: "이 과목에서 LLM 개발 전 과정(데이터 → 구조 → 사전 훈련 → 미세 튜닝 → 평가)을 직접 구현했습니다. 실무 LLM은 여기에 몇 단계가 더해집니다.", bullets: [
      "**선호도 튜닝**: 사람이 더 선호하는 응답을 학습 (RLHF, DPO) → 보너스 `Chapter07/04_preference-tuning-with-dpo`",
      "**데이터셋 생성**: 다른 LLM으로 지시 데이터를 합성 → `Chapter07/05_dataset-generation`",
      "**효율적 미세 튜닝**: LoRA, QLoRA (부록 E)",
      "**더 큰 공개 모델**: Llama, Qwen, Gemma 계열 가중치 + Hugging Face 생태계",
      "**최신 정보 추적**: arXiv, 논문 리뷰 블로그, 오픈소스 저장소 릴리스 노트",
    ], side: { title: "학기 마무리 프로젝트 아이디어", dark: true, text: ["① 전공 과목 Q&A 데이터 200개로 SFT", "② 6장 분류 + 7장 생성을 결합한 메일 분류·답장 초안 도구", "③ LoRA로 Colab 무료 GPU에서 355M 미세 튜닝", "④ DPO 보너스 재현과 전후 비교"] } },
    { type: "trouble", rows: [
      ["`LLVM ERROR: inconsistency in registered CommandLine options` (훈련 중 커널 종료)", "최신 TensorFlow와 PyTorch가 한 프로세스에서 LLVM 충돌", "`gpt_download` (텐서플로) import **전에** `import torch._dynamo` 실행 — 슬라이드 코드에 반영됨"],
      ["`CUDA out of memory` (355M 훈련)", "가중치+그레이디언트+AdamW 상태", "batch_size 4/2, 124M 사용, 부록 E LoRA"],
      ["`RuntimeError: Ollama가 실행 중이 아닙니다`", "ollama serve 미실행", "별도 터미널에서 `ollama serve`, `curl localhost:11434`"],
      ["`URLError: Connection refused` (11434)", "Ollama 포트 미개방 / Colab 환경", "로컬에서 실행, 또는 사람 평가(실습 7-4)로 대체"],
      ["`점수로 변환할 수 없습니다: I'd rate...`", "Llama 3가 숫자 외 문장 출력", "'Respond with the integer number only' 유지, 정규식으로 숫자 추출"],
      ["응답이 끝나지 않고 계속 생성", "`eos_id` 미지정 또는 훈련 부족", "`eos_id=50256`, 에포크·데이터 확인"],
      ["응답에 `### Instruction:` 이 또 나옴", "미세 튜닝 전 모델 사용 / 템플릿 불일치", "SFT 가중치 로드 확인, format_input 동일하게"],
      ["355M 다운로드가 매우 느림", "1.42GB 파일", "수업 전 미리 다운로드, 드라이브·링크 재사용"],
    ] },
    { type: "quiz", qs: [
      { q: "지시 미세 튜닝에서 출력층을 바꾸지 않는 이유는?", a: "응답도 결국 어휘 전체에서 다음 토큰을 고르는 생성 작업이기 때문 (분류처럼 클래스 수가 정해져 있지 않음)" },
      { q: "타깃 패딩 중 첫 번째 50256을 남기는 이유는?", a: "모델이 응답이 끝나면 <|endoftext|>를 출력하도록 학습해야 생성 종료가 가능하기 때문" },
      { q: "-100이 손실 계산에서 무시되는 원리는?", a: "PyTorch cross_entropy의 기본 ignore_index가 -100이라 해당 위치가 평균에서 제외됨" },
      { q: "배치별 패딩(collate)이 6장의 전체 고정 길이 패딩보다 나은 점은?", a: "배치 안 최장 길이까지만 채워 불필요한 패딩 토큰 계산을 줄임 (메모리·시간 절약)" },
      { q: "LLM 심사관 채점에서 temperature 0과 seed를 고정하는 이유는?", a: "같은 입력에 항상 같은 점수가 나오도록 해 평가의 재현성을 확보하기 위해" },
      { q: "문자열 일치(정확히 같은 문장)로 평가하면 안 되는 이유는?", a: "의미가 같지만 표현이 다른 정답(예: 'as fast as a bullet')을 오답으로 처리하기 때문" },
    ] },
    { type: "summary", items: [
      "지시 데이터 1,100개 → Alpaca 템플릿으로 포맷, 85/5/10 분할",
      "커스텀 collate: 배치별 패딩, 타깃 한 칸 이동, 패딩 -100 마스킹",
      "GPT-2 355M을 lr 5e-5로 2 에포크 SFT (5장 훈련 함수 재사용)",
      "eos_id로 생성 종료, 프롬프트 길이만큼 잘라 응답 추출",
      "Ollama + Llama 3로 0~100점 자동 채점 (평균 약 50점)",
      "다음 단계: 선호도 튜닝(DPO), LoRA, 더 큰 공개 모델",
    ], next: "부록 D에서 학습률 웜업·코사인 감쇠·그레이디언트 클리핑으로 훈련 루프를 개선하고, 부록 E에서 LoRA로 적은 자원으로 미세 튜닝합니다." },
    { type: "credits" },
  ],
};
