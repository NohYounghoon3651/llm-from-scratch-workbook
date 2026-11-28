# 2장 텍스트 데이터 다루기 — 슬라이드 코드 실행 스크립트 (tools/docs/gen.js 로 생성, 직접 수정 금지)
# 슬라이드와 같은 순서로 실행합니다. 장 폴더의 실습 준비 슬라이드대로 파일을 복사한 작업 폴더에서 실행하세요.
# 빈칸 채우기 슬라이드는 주석으로만 넣었습니다 (workbook/ch02-워크시트.md 참고).

# %% 2.2 원본 텍스트 불러오기
import os
import urllib.request

if not os.path.exists("the-verdict.txt"):
    url = ("https://raw.githubusercontent.com/rasbt/"
           "LLMs-from-scratch/main/ch02/01_main-chapter-code/"
           "the-verdict.txt")
    file_path = "the-verdict.txt"
    urllib.request.urlretrieve(url, file_path)

with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

print("총 문자 개수:", len(raw_text))
print(raw_text[:99])

# %% 2.2 정규식으로 단계별 토큰화
import re
text = "Hello, world. This, is a test."

# ① 공백 기준 분리 (공백도 보존)
result = re.split(r'(\s)', text)
print(result)

# ② 쉼표·마침표도 분리
result = re.split(r'([,.]|\s)', text)

# ③ 빈 문자열·공백 항목 제거
result = [item for item in result if item.strip()]
print(result)

# ④ 더 많은 구두점과 '--' 처리
text = "Hello, world. Is this-- a test?"
result = re.split(r'([,.:;?_!"()\']|--|\s)', text)
result = [item.strip() for item in result if item.strip()]
print(result)

# %% 2.2 소설 전체 토큰화
preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
preprocessed = [item.strip() for item in preprocessed
                if item.strip()]
print(preprocessed[:30])
print(len(preprocessed))

# %% 2.3 어휘사전 만들기
all_words = sorted(set(preprocessed))
vocab_size = len(all_words)
print(vocab_size)

vocab = {token: integer
         for integer, token in enumerate(all_words)}

for i, item in enumerate(vocab.items()):
    print(item)
    if i >= 5:
        break

# %% 2.3 SimpleTokenizerV1 클래스
class SimpleTokenizerV1:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i:s for s,i in vocab.items()}

    def encode(self, text):
        preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        preprocessed = [
            item.strip() for item in preprocessed if item.strip()
        ]
        ids = [self.str_to_int[s] for s in preprocessed]
        return ids

    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])
        # 구둣점 문자 앞의 공백을 삭제합니다.
        text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)
        return text

# %% 2.3 인코드와 디코드 실행
tokenizer = SimpleTokenizerV1(vocab)

text = """"It's the last he painted, you know,"
           Mrs. Gisburn said with pardonable pride."""
ids = tokenizer.encode(text)
print(ids)

print(tokenizer.decode(ids))

# 어휘사전에 없는 단어가 있으면? (의도된 오류)
try:
    tokenizer.encode("Hello, do you like tea?")   # KeyError 발생 (의도된 오류)
except KeyError as e:
    print('의도된 KeyError:', e)

# %% 2.4 SimpleTokenizerV2: 모르는 단어 처리
all_tokens = sorted(list(set(preprocessed)))
all_tokens.extend(["<|endoftext|>", "<|unk|>"])
vocab = {token:integer for integer,token in enumerate(all_tokens)}
print(len(vocab.items()))          # 1132

class SimpleTokenizerV2:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = { i:s for s,i in vocab.items()}

    def encode(self, text):
        preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        preprocessed = [item.strip() for item in preprocessed if item.strip()]
        preprocessed = [
            item if item in self.str_to_int
            else "<|unk|>" for item in preprocessed
        ]
        ids = [self.str_to_int[s] for s in preprocessed]
        return ids

    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])
        text = re.sub(r'\s+([,.:;?!"()\'])', r'\1', text)
        return text

# %% 2.4 V2 실행 결과
tokenizer = SimpleTokenizerV2(vocab)

text1 = "Hello, do you like tea?"
text2 = "In the sunlit terraces of the palace."
text = " <|endoftext|> ".join((text1, text2))
print(text)

print(tokenizer.encode(text))
print(tokenizer.decode(tokenizer.encode(text)))

# %% 2.5 tiktoken으로 GPT-2 토크나이저 사용
import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")

text = (
    "Hello, do you like tea? <|endoftext|> In the sunlit terraces"
     "of someunknownPlace."
)

integers = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
print(integers)

strings = tokenizer.decode(integers)
print(strings)

# %% 2.6 입력-타깃 쌍의 원리
enc_text = tokenizer.encode(raw_text)
print(len(enc_text))              # 5145

enc_sample = enc_text[50:]
context_size = 4

x = enc_sample[:context_size]
y = enc_sample[1:context_size+1]
print(f"x: {x}")
print(f"y:      {y}")

for i in range(1, context_size+1):
    context = enc_sample[:i]
    desired = enc_sample[i]
    print(tokenizer.decode(context), "---->",
          tokenizer.decode([desired]))

# %% 2.6 GPTDatasetV1 클래스
import torch
from torch.utils.data import Dataset, DataLoader

class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        # 전체 텍스트를 토큰화합니다.
        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})
        assert len(token_ids) > max_length, "토큰화된 입력의 개수는 적어도 max_length+1과 같아야 합니다."

        # 슬라이딩 윈도를 사용해 책을 max_length 길이의 중첩된 시퀀스로 나눕니다.
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1: i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]

# %% 2.6 create_dataloader_v1 함수
def create_dataloader_v1(txt, batch_size=4, max_length=256,
                         stride=128, shuffle=True, drop_last=True,
                         num_workers=0):

    # 토크나이저를 초기화합니다.
    tokenizer = tiktoken.get_encoding("gpt2")

    # 데이터셋을 만듭니다.
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)

    # 데이터 로더를 만듭니다.
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers
    )

    return dataloader

# %% 2.6 데이터 로더 동작 확인
dataloader = create_dataloader_v1(
    raw_text, batch_size=1, max_length=4,
    stride=1, shuffle=False
)
data_iter = iter(dataloader)
print(next(data_iter))
print(next(data_iter))

dataloader = create_dataloader_v1(
    raw_text, batch_size=8, max_length=4,
    stride=4, shuffle=False)
inputs, targets = next(iter(dataloader))
print("입력:\n", inputs[:3])
print("타깃:\n", targets[:3])

# %% [빈칸 실습] 슬라이딩 윈도 직접 구현
# import math
# 
# def make_pairs(token_ids, max_length, stride):
#     inputs, targets = [], []
#     for i in range(0, ____________, stride):     # (A)
#         inputs.append(token_ids[i : ____________])   # (B)
#         targets.append(token_ids[____________ : i + max_length + 1])  # (C)
#     return inputs, targets
# 
# ids = list(range(10))          # [0, 1, ..., 9]
# x, y = make_pairs(ids, max_length=3, stride=2)
# print(x)   # 기대: [[0,1,2],[2,3,4],[4,5,6],[6,7,8]]
# print(y)   # 기대: [[1,2,3],[3,4,5],[5,6,7],[7,8,9]]
# 
# # (D) 위 결과에서 샘플 개수를 공식으로 계산하면?
# n_samples = ____________

# %% 2.7 임베딩 층은 '룩업 테이블'
input_ids = torch.tensor([2, 3, 5, 1])

vocab_size = 6
output_dim = 3

torch.manual_seed(123)
embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
print(embedding_layer.weight)

print(embedding_layer(torch.tensor([3])))

print(embedding_layer(input_ids))

# %% 2.8 토큰 + 위치 임베딩 코드
vocab_size = 50257
output_dim = 256
token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)

max_length = 4
dataloader = create_dataloader_v1(
    raw_text, batch_size=8, max_length=max_length,
    stride=max_length, shuffle=False
)
data_iter = iter(dataloader)
inputs, targets = next(data_iter)
print("입력 크기:", inputs.shape)                 # torch.Size([8, 4])

token_embeddings = token_embedding_layer(inputs)
print(token_embeddings.shape)                     # torch.Size([8, 4, 256])

context_length = max_length
pos_embedding_layer = torch.nn.Embedding(context_length, output_dim)
pos_embeddings = pos_embedding_layer(torch.arange(max_length))
print(pos_embeddings.shape)                       # torch.Size([4, 256])

input_embeddings = token_embeddings + pos_embeddings
print(input_embeddings.shape)                     # torch.Size([8, 4, 256])
