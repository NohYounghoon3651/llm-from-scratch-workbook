# 7장 지시를 따르도록 미세 튜닝하기 — 슬라이드 코드 실행 스크립트 (tools/docs/gen.js 로 생성, 직접 수정 금지)
# 슬라이드와 같은 순서로 실행합니다. 장 폴더의 실습 준비 슬라이드대로 파일을 복사한 작업 폴더에서 실행하세요.
# 빈칸 채우기 슬라이드는 주석으로만 넣었습니다 (workbook/ch07-워크시트.md 참고).

# %% 7.2 데이터 다운로드와 샘플 확인
import json, os, urllib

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
print("샘플 예시:\n", data[50])
print("다른 샘플:\n", data[999])

# %% 7.2 Alpaca 스타일 프롬프트 포맷
def format_input(entry):
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    input_text = (f"\n\n### Input:\n{entry['input']}"
                  if entry["input"] else "")
    return instruction_text + input_text

model_input = format_input(data[50])
desired_response = f"\n\n### Response:\n{data[50]['output']}"
print(model_input + desired_response)

# %% 7.2 85 / 5 / 10 분할
train_portion = int(len(data) * 0.85)  # 훈련 85%
test_portion = int(len(data) * 0.1)    # 테스트 10%
val_portion = len(data) - train_portion - test_portion  # 검증 5%

train_data = data[:train_portion]
test_data = data[train_portion:train_portion + test_portion]
val_data = data[train_portion + test_portion:]

print("훈련 세트 길이:", len(train_data))
print("검증 세트 길이:", len(val_data))
print("테스트 세트 길이:", len(test_data))

# %% 7.3 InstructionDataset
import torch
from torch.utils.data import Dataset

class InstructionDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data
        # 텍스트 토큰화
        self.encoded_texts = []
        for entry in data:
            instruction_plus_input = format_input(entry)
            response_text = f"\n\n### Response:\n{entry['output']}"
            full_text = instruction_plus_input + response_text
            self.encoded_texts.append(tokenizer.encode(full_text))

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)

import tiktoken
tokenizer = tiktoken.get_encoding("gpt2")
print(tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"}))
# [50256]

# %% 7.3 custom_collate_fn (최종)
def custom_collate_fn(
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
    return inputs_tensor, targets_tensor

# %% 7.3 collate 결과를 장난감 배치로 확인
inputs_1 = [0, 1, 2, 3, 4]
inputs_2 = [5, 6]
inputs_3 = [7, 8, 9]
batch = (inputs_1, inputs_2, inputs_3)

# 앞 슬라이드의 custom_collate_fn 으로 확인
inputs, targets = custom_collate_fn(batch)
print(inputs)
print(targets)

# %% 7.3 -100은 손실 계산에서 어떻게 무시될까
logits_1 = torch.tensor(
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
print("loss_1 == loss_3:", loss_1 == loss_3)

# %% [빈칸 실습] collate 함수 핵심 줄 채우기
# def my_collate(batch, pad_id=50256, ignore=-100):
#     L = max(len(item) + ____ for item in batch)          # (A)
#     xs, ys = [], []
#     for item in batch:
#         seq = item.copy() + [pad_id]
#         seq = seq + [pad_id] * (L - len(seq))
#         x = torch.tensor(seq[____])                       # (B) 입력
#         y = torch.tensor(seq[____])                       # (C) 타깃
#         pad_pos = torch.nonzero(y == pad_id).squeeze()
#         if pad_pos.numel() > ____:                        # (D)
#             y[pad_pos[____]] = ignore                     # (E)
#         xs.append(x); ys.append(y)
#     return torch.stack(xs), torch.stack(ys)
# 
# x, y = my_collate([[0,1,2,3,4], [5,6], [7,8,9]])
# print(x); print(y)
# # 추가: 응답 부분만 학습시키려면 어디를 -100으로 바꿔야 할까?

# %% 7.4 데이터 로더 생성
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    print(inputs.shape, targets.shape)

# %% 7.5 GPT-2 medium (355M) 로드
import torch._dynamo   # TensorFlow 보다 먼저 로드 (최신 버전 조합의 LLVM 충돌 방지)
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
print(response_text)

# %% 7.6 미세 튜닝 실행 (2 에포크)
from previous_chapters import calc_loss_loader, train_model_simple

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
print(f"훈련 소요 시간: {(time.time() - start_time) / 60:.2f}분")

# %% 7.7 테스트 세트 응답 확인
torch.manual_seed(123)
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
    print(f"\n올바른 응답:\n>> {entry['output']}")
    print(f"\n모델 응답:\n>> {response_text.strip()}")
    print("-------------------------------------")

# %% 7.7 전체 응답 저장과 모델 저장
from tqdm import tqdm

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
# model.load_state_dict(torch.load("gpt2-medium355M-sft.pth"))

# %% 7.8 query_model: Ollama REST API 호출
import urllib.request, json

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
# Llamas are herbivores, which means they primarily feed on plant-based foods. ...

# %% 7.8 채점 프롬프트와 평균 점수
def generate_model_scores(json_data, json_key, model="llama3"):
    scores = []
    for entry in tqdm(json_data, desc="점수 입력"):
        prompt = (
            f"Given the input `{format_input(entry)}` "
            f"and correct output `{entry['output']}`, "
            f"score the model response `{entry[json_key]}`"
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
print(f"평균 점수: {sum(scores)/len(scores):.2f}")
