module.exports = {
  title: "6장 텍스트 분류를 위한 미세 튜닝", short: "6장 분류 미세 튜닝",
  slides: [
    { type: "cover", kicker: "CHAPTER 6 · 실습 워크북", title: "텍스트 분류를 위한\n미세 튜닝", subtitle: "사전 훈련된 GPT-2에 분류 헤드를 달아 SMS 스팸 분류기로 미세 튜닝하고, 정확도 95% 이상을 달성합니다", meta: "교재: 6장 (6.1~6.8)  |  노트북: Chapter06/01_main-chapter-code/ch06.ipynb  |  소요: 6시간 (3회차)  |  GPU 1분 / CPU 약 10~20분", chips: ["데이터셋", "패딩", "분류 헤드", "정확도", "스팸 분류기"], hi: 2 },
    { type: "cards", title: "학습 목표", tag: { text: "목표", kind: "concept" }, cards: [
      { h: "데이터 준비", t: "불균형 데이터를 균형 맞추고, 훈련·검증·테스트로 분할하고, **패딩**으로 길이를 맞춘다" },
      { h: "모델 개조", t: "출력층을 50,257 → **2개 클래스**로 바꾸고 일부 층만 학습하도록 동결한다" },
      { h: "손실과 정확도", t: "**마지막 토큰의 로짓**으로 분류 손실과 정확도를 계산한다" },
      { h: "미세 튜닝과 활용", t: "5 에포크 미세 튜닝 후 새 메시지를 분류하고 모델을 저장한다" },
    ] },
    { type: "steps", title: "분류 미세 튜닝 3단계", steps: [
      { h: "1단계: 데이터셋 준비", t: ["다운로드·전처리", "균형 맞추기·분할", "데이터 로더 (6.2~6.3)"] },
      { h: "2단계: 모델 설정", t: ["GPT-2 가중치 로드", "분류 헤드 추가", "손실·정확도 함수 (6.4~6.6)"] },
      { h: "3단계: 미세 튜닝·사용", t: ["훈련과 평가", "새 텍스트 분류", "저장·로드 (6.7~6.8)"] },
    ], foot: "분류 미세 튜닝은 지시 미세 튜닝(7장)보다 데이터와 연산이 적게 들어, LLM을 실무 문제에 적용하는 가장 빠른 방법입니다." },
    { type: "table", title: "6.1 미세 튜닝의 두 갈래 다시 보기", head: ["", "분류 미세 튜닝 (이 장)", "지시 미세 튜닝 (7장)"], colW: [2.3, 4.9, 4.9], rows: [
      ["할 수 있는 일", "미리 정한 클래스 중 하나 고르기 (스팸/정상)", "다양한 지시를 이해하고 자유롭게 응답"],
      ["범용성", "낮음 (학습한 작업 전용)", "높음"],
      ["필요 데이터", "적음 (이 장: 약 1,000개)", "많음 (지시-응답 쌍)"],
      ["출력층", "**교체** (768 → 클래스 수)", "그대로 (768 → 50,257)"],
      ["대표 예", "감성 분석, 문서 분류, 의도 분류", "챗봇, 요약·번역 비서"],
    ] },
    { type: "code", lang: "bash", title: "실습 준비", code:
`(.venv) $ mkdir -p ~/llm/my-labs/ch06 && cd ~/llm/my-labs/ch06
(.venv) $ SRC=~/llm/llm-from-scratch-workbook/Chapter06/01_main-chapter-code
(.venv) $ cp $SRC/ch06.ipynb $SRC/previous_chapters.py $SRC/gpt_download.py .

# 5장에서 받은 GPT-2 124M 가중치 재사용 (다시 받지 않도록)
(.venv) $ ln -s ~/llm/my-labs/ch05/gpt2 gpt2
(.venv) $ ls gpt2/124M
checkpoint  encoder.json  hparams.json  model.ckpt.data-00000-of-00001
model.ckpt.index  model.ckpt.meta  vocab.bpe

# pandas 확인 (데이터셋 로딩)
(.venv) $ python -c "import pandas; print(pandas.__version__)"`, points: [
      "`ln -s` 심볼릭 링크로 약 500MB 가중치를 중복 다운로드하지 않음",
      "Colab은 드라이브 작업 폴더를 유지하면 같은 효과",
      "SMS 데이터셋은 노트북이 UCI 저장소에서 자동으로 받음 (실패 시 백업 URL)",
      "GPU가 없으면 6.7절 훈련이 10~20분 걸릴 수 있으니 수업 전에 미리 실행해 두기",
    ] },

    { type: "section", num: "1", title: "데이터셋 준비", desc: "6.2절 · SMS Spam Collection 다운로드, 균형 맞추기, 분할" },
    { type: "code", title: "6.2 데이터 다운로드", file: "ch06.ipynb", code:
`import urllib.request
import zipfile
import os
from pathlib import Path

url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
zip_path = "sms_spam_collection.zip"
extracted_path = "sms_spam_collection"
data_file_path = Path(extracted_path) / "SMSSpamCollection.tsv"

def download_and_unzip_spam_data(url, zip_path, extracted_path, data_file_path):
    if data_file_path.exists():
        print(f"{data_file_path}가 이미 있어 다운로드 및 압축 해제를 건너뜁니다.")
        return
    # 파일을 다운로드 합니다.
    with urllib.request.urlopen(url) as response:
        with open(zip_path, "wb") as out_file:
            out_file.write(response.read())
    # 파일 압축을 풉니다.
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extracted_path)
    # .tsv 파일 확장자를 추가합니다.
    original_file_path = Path(extracted_path) / "SMSSpamCollection"
    os.rename(original_file_path, data_file_path)
    print(f"파일이 다운로드되어 {data_file_path}에 저장되었습니다.")

try:
    download_and_unzip_spam_data(url, zip_path, extracted_path, data_file_path)
except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
    print(f"기본 URL 실패: {e}. 백업 URL을 시도합니다...")
    url = "https://f001.backblazeb2.com/file/LLMs-from-scratch/sms%2Bspam%2Bcollection.zip"
    download_and_unzip_spam_data(url, zip_path, extracted_path, data_file_path)`, points: [
      "UCI 머신러닝 저장소의 SMS Spam Collection (약 200KB)",
      "이미 파일이 있으면 다시 받지 않음",
      "기본 URL이 실패하면 저자가 준비한 **백업 URL** 로 자동 재시도",
      "압축을 풀면 확장자 없는 `SMSSpamCollection` 파일 → `.tsv` 로 이름 변경",
      "탭(`\\t`)으로 구분된 `레이블<TAB>문자 메시지` 형식",
    ] },
    { type: "codeout", title: "6.2 데이터 확인", file: "ch06.ipynb", code:
`import pandas as pd
df = pd.read_csv(data_file_path, sep="\\t", header=None,
                 names=["Label", "Text"])
print(df)
print(df["Label"].value_counts())`, out:
`     Label   Text
0      ham   Go until jurong point, crazy..
1      ham   Ok lar... Joking wif u oni...
2     spam   Free entry in 2 a wkly comp ...
...
[5572 rows x 2 columns]

Label
ham     4825
spam     747`, check: "ham(정상) 4,825개, spam 747개로 **크게 불균형**합니다. 모든 메시지를 ham이라고만 답해도 정확도 86.6%가 나오므로, 정확도만 보면 속기 쉽습니다." },
    { type: "code", title: "6.2 균형 맞추기와 70/10/20 분할", file: "ch06.ipynb", code:
`def create_balanced_dataset(df):
    # "스팸" 샘플 개수 세기
    num_spam = df[df["Label"] == "spam"].shape[0]
    # "스팸" 샘플 개수와 일치하도록 "햄" 샘플을 무작위로 샘플링
    ham_subset = df[df["Label"] == "ham"].sample(num_spam, random_state=123)
    # "햄"과 "스팸"을 합침
    balanced_df = pd.concat([ham_subset, df[df["Label"] == "spam"]])
    return balanced_df

balanced_df = create_balanced_dataset(df)
print(balanced_df["Label"].value_counts())     # ham 747, spam 747
balanced_df["Label"] = balanced_df["Label"].map({"ham": 0, "spam": 1})

def random_split(df, train_frac, validation_frac):
    df = df.sample(frac=1, random_state=123).reset_index(drop=True)   # 전체 섞기
    train_end = int(len(df) * train_frac)
    validation_end = train_end + int(len(df) * validation_frac)
    train_df = df[:train_end]
    validation_df = df[train_end:validation_end]
    test_df = df[validation_end:]
    return train_df, validation_df, test_df

train_df, validation_df, test_df = random_split(balanced_df, 0.7, 0.1)   # 테스트 0.2
train_df.to_csv("train.csv", index=None)
validation_df.to_csv("validation.csv", index=None)
test_df.to_csv("test.csv", index=None)`, points: [
      "**언더샘플링**: 많은 쪽(ham)을 적은 쪽 개수(747)에 맞춰 무작위 추출 → 총 1,494개",
      "레이블을 정수로: ham → 0, spam → 1",
      "`random_state=123`: 누구나 같은 분할을 얻도록 고정",
      "분할 결과: 훈련 1,045 / 검증 149 / 테스트 300",
      "버려진 ham 4,078개는 실습 6-4에서 추가 테스트로 활용 가능",
    ] },
    { type: "lab", id: "6-1", title: "데이터 탐색 (EDA)", goal: "스팸과 정상 메시지의 특징을 통계로 비교하고 모델 입력 길이를 결정하는 근거를 만든다",
      steps: ["원본 `df` 에서 클래스별 **글자 수**와 **GPT-2 토큰 수** 분포를 히스토그램으로 비교", "클래스별 평균·최대 토큰 수를 표로 정리", "spam에만 자주 나오는 단어 상위 15개 출력 (`collections.Counter` 사용, 소문자화)", "숫자·URL·'free'·'call' 포함 비율을 클래스별로 계산", "최대 토큰 수가 GPT-2 문맥 길이 1024보다 충분히 짧은지 확인"],
      check: ["히스토그램 2개 (글자/토큰)", "spam 특징 단어 목록", "최대 토큰 수 확인 (훈련 세트 기준 120)"],
      submit: "EDA 노트북 + 발견한 특징 3가지",
      answer: "일반적으로 spam이 더 길고(평균 토큰 수 큼), 숫자·'free','call','txt','claim','prize' 비율이 높음. 균형 데이터 훈련 세트의 최장 메시지는 120토큰 → 6.3절 패딩 길이." },

    { type: "section", num: "2", title: "데이터 로더 만들기", desc: "6.3절 · 패딩으로 길이 통일, SpamDataset" },
    { type: "bullets", title: "길이가 다른 메시지를 배치로 묶는 법", lead: "텐서로 묶으려면 배치 안의 모든 시퀀스 길이가 같아야 합니다. 두 가지 선택지가 있습니다.", bullets: [
      "**자르기(truncate)**: 가장 짧은 메시지 길이에 맞춤 → 정보 손실 큼",
      "**패딩(padding)**: 가장 긴 메시지 길이에 맞춰 짧은 메시지 뒤를 채움 → 이 장의 선택",
      "패딩 토큰으로 `<|endoftext|>` (ID **50256**) 사용 → GPT-2 어휘에 이미 있음",
      "훈련 세트의 최장 길이 **120**에 맞추고, 검증·테스트도 같은 길이로 자르거나 채움",
      "7장에서는 배치마다 길이를 맞추는 **커스텀 collate 함수**로 더 효율적으로 처리",
    ], side: { title: "패딩 예시", dark: true, text: ["`[5211, 345, 423, 640]`", "→ `[5211, 345, 423, 640,`", "`  50256, 50256, ..., 50256]`", "길이 120까지 채움", "분류는 **마지막 토큰** 출력으로 하므로, 패딩 위치가 결과에 영향을 줍니다 (실습 6-3 토론)"] } },
    { type: "code", title: "6.3 SpamDataset 클래스", file: "ch06.ipynb", code:
`import torch
from torch.utils.data import Dataset
import tiktoken
tokenizer = tiktoken.get_encoding("gpt2")

class SpamDataset(Dataset):
    def __init__(self, csv_file, tokenizer, max_length=None, pad_token_id=50256):
        self.data = pd.read_csv(csv_file)
        # 텍스트 토큰화
        self.encoded_texts = [tokenizer.encode(text) for text in self.data["Text"]]

        if max_length is None:
            self.max_length = self._longest_encoded_length()
        else:
            self.max_length = max_length
            # max_length보다 긴 시퀀스 자르기
            self.encoded_texts = [encoded_text[:self.max_length]
                                  for encoded_text in self.encoded_texts]
        # 가장 긴 시퀀스에 맞춰 패딩하기
        self.encoded_texts = [
            encoded_text + [pad_token_id] * (self.max_length - len(encoded_text))
            for encoded_text in self.encoded_texts
        ]

    def __getitem__(self, index):
        encoded = self.encoded_texts[index]
        label = self.data.iloc[index]["Label"]
        return (torch.tensor(encoded, dtype=torch.long),
                torch.tensor(label, dtype=torch.long))

    def __len__(self):
        return len(self.data)

    def _longest_encoded_length(self):
        return max(len(encoded_text) for encoded_text in self.encoded_texts)`, points: [
      "`max_length=None` (훈련): 데이터에서 가장 긴 길이를 자동 계산 → 120",
      "검증·테스트: `max_length=train_dataset.max_length` 로 **훈련과 같은 길이** 강제",
      "레이블은 `torch.long` 정수 텐서 (cross_entropy 요구사항)",
      "모든 토큰화를 `__init__` 에서 미리 수행 → 훈련 중 반복 계산 없음",
    ] },
    { type: "codeout", title: "6.3 데이터셋과 데이터 로더 생성", file: "ch06.ipynb", code:
`train_dataset = SpamDataset("train.csv", max_length=None,
                            tokenizer=tokenizer)
print(train_dataset.max_length)
val_dataset = SpamDataset("validation.csv",
    max_length=train_dataset.max_length, tokenizer=tokenizer)
test_dataset = SpamDataset("test.csv",
    max_length=train_dataset.max_length, tokenizer=tokenizer)

from torch.utils.data import DataLoader
torch.manual_seed(123)
train_loader = DataLoader(train_dataset, batch_size=8,
    shuffle=True, num_workers=0, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=8,
    num_workers=0, drop_last=False)
test_loader = DataLoader(test_dataset, batch_size=8,
    num_workers=0, drop_last=False)

for input_batch, target_batch in train_loader:
    pass
print("입력 배치 차원:", input_batch.shape)
print("레이블 배치 차원", target_batch.shape)
print(f"{len(train_loader)}개 훈련 배치")`, out:
`120

입력 배치 차원: torch.Size([8, 120])
레이블 배치 차원 torch.Size([8])

130개 훈련 배치
19개 검증 배치
38개 테스트 배치`, check: "5장 데이터 로더와 비교하세요. 5장은 타깃이 **토큰 시퀀스** `(8, 256)` 였지만, 여기서는 타깃이 **샘플당 레이블 하나** `(8,)` 입니다." },

    { type: "section", num: "3", title: "모델 준비: 가중치 로드와 분류 헤드", desc: "6.4 ~ 6.5절 · 사전 훈련 모델 확인, 출력층 교체, 층 동결" },
    { type: "codeout", title: "6.4 사전 훈련된 GPT-2 로드와 확인", file: "ch06.ipynb", code:
`CHOOSE_MODEL = "gpt2-small (124M)"
BASE_CONFIG = {"vocab_size": 50257, "context_length": 1024,
               "drop_rate": 0.0, "qkv_bias": True}
model_configs = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    # medium/large/xl 생략
}
BASE_CONFIG.update(model_configs[CHOOSE_MODEL])

import torch._dynamo   # TensorFlow 보다 먼저 로드 (최신 버전 조합의 LLVM 충돌 방지)
from gpt_download import download_and_load_gpt2
from previous_chapters import GPTModel, load_weights_into_gpt
settings, params = download_and_load_gpt2(model_size="124M", models_dir="gpt2")
model = GPTModel(BASE_CONFIG)
load_weights_into_gpt(model, params)
model.eval()

text_2 = ("Is the following text 'spam'? Answer with 'yes' or 'no':"
          " 'You are a winner you have been specially"
          " selected to receive $1000 cash or a $2000 award.'")
from previous_chapters import generate_text_simple, text_to_token_ids, token_ids_to_text
token_ids = generate_text_simple(model=model,
    idx=text_to_token_ids("Every effort moves you", tokenizer),
    max_new_tokens=15, context_size=BASE_CONFIG["context_length"])
print(token_ids_to_text(token_ids, tokenizer))
token_ids = generate_text_simple(model=model,
    idx=text_to_token_ids(text_2, tokenizer),
    max_new_tokens=23, context_size=BASE_CONFIG["context_length"])
print(token_ids_to_text(token_ids, tokenizer))`, out:
`"Every effort moves you" →
 Every effort moves you forward.
 The first step is to understand
 the importance of your work

스팸 질문 →
 ...award.'
 The following text 'spam'? Answer
 with 'yes' or 'no': 'You are a
 winner`, split: 7.6, check: "사전 훈련만 된 GPT-2는 문장은 자연스럽게 잇지만 **지시를 따르지 못합니다**(질문을 반복할 뿐). 그래서 분류용 미세 튜닝(이 장)이나 지시 미세 튜닝(7장)이 필요합니다." },
    { type: "stack", title: "6.5 분류 헤드로 출력층 교체", sideTitle: "무엇을 학습시킬까", layers: [
      { name: "토큰 임베딩 + 위치 임베딩", shape: "동결 ❄" },
      { name: "트랜스포머 블록 1 ~ 11", shape: "동결 ❄", dark: true },
      { name: "트랜스포머 블록 12 (마지막)", shape: "학습 🔥", hi: true },
      { name: "최종 LayerNorm", shape: "학습 🔥", hi: true },
      { name: "출력층 Linear(768 → 2)  ← 새로 교체", shape: "학습 🔥", hi: true },
    ], points: [
      "출력층을 `nn.Linear(768, 2)` 로 바꾸면 로짓이 **2개**(ham, spam 점수)",
      "모든 파라미터를 먼저 `requires_grad=False` 로 **동결**",
      "새 출력층 + 마지막 블록 + 최종 LayerNorm만 학습 가능하게 풀기",
      "아래쪽 층은 일반적인 언어 지식, 위쪽 층은 작업 특화 특성을 담당 → 위쪽만 조정해도 충분",
      "학습 파라미터가 줄어 **빠르고 과대적합에 강함**",
    ] },
    { type: "codeout", title: "6.5 동결, 헤드 교체, 출력 확인", file: "ch06.ipynb", code:
`for param in model.parameters():
    param.requires_grad = False

torch.manual_seed(123)
num_classes = 2
model.out_head = torch.nn.Linear(
    in_features=BASE_CONFIG["emb_dim"], out_features=num_classes)

for param in model.trf_blocks[-1].parameters():
    param.requires_grad = True
for param in model.final_norm.parameters():
    param.requires_grad = True

inputs = tokenizer.encode("Do you have time")
inputs = torch.tensor(inputs).unsqueeze(0)
with torch.no_grad():
    outputs = model(inputs)
print("출력:\\n", outputs)
print("출력 차원:", outputs.shape)
print("마지막 출력 토큰:", outputs[:, -1, :])`, out:
`출력:
 tensor([[[-1.5854,  0.9904],
         [-3.7235,  7.4548],
         [-2.2661,  6.6049],
         [-3.5983,  3.9902]]])
출력 차원: torch.Size([1, 4, 2])

마지막 출력 토큰:
 tensor([[-3.5983,  3.9902]])`, check: "새로 만든 `nn.Linear` 는 기본값이 `requires_grad=True` 이므로 따로 풀 필요가 없습니다. 출력이 `(1, 4, 50257)` 대신 `(1, 4, 2)` 가 되었습니다." },
    { type: "bullets", title: "왜 '마지막' 토큰의 출력을 쓸까", lead: "코잘 어텐션 때문에 각 위치는 **자기와 그 이전 토큰만** 볼 수 있습니다(3장).", bullets: [
      "첫 번째 토큰의 출력은 첫 단어 하나만 본 정보",
      "**마지막 토큰의 출력만이 문장 전체를 본** 유일한 위치",
      "그래서 분류에는 `outputs[:, -1, :]` 의 로짓 2개를 사용",
      "주의: 패딩 때문에 '마지막 위치'가 실제로는 `<|endoftext|>` 패딩 토큰일 수 있음",
      "- 이 장의 방식은 패딩 토큰도 앞의 모든 토큰을 보므로 동작은 함",
      "- 실습 6-3에서 '실제 마지막 토큰' 위치를 쓰는 방식과 비교",
    ], side: { title: "BERT라면?", text: ["양방향 인코더인 BERT는 문장 맨 앞의 특수 토큰 `[CLS]` 출력으로 분류합니다.", "GPT는 단방향이라 정반대로 **맨 끝** 토큰을 사용합니다."] } },

    { type: "section", num: "4", title: "분류 손실과 정확도", desc: "6.6절 · argmax 예측, calc_accuracy_loader, 분류용 calc_loss_batch" },
    { type: "code", title: "6.6 정확도 계산 함수", file: "ch06.ipynb", code:
`def calc_accuracy_loader(data_loader, model, device, num_batches=None):
    model.eval()
    correct_predictions, num_examples = 0, 0

    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            input_batch, target_batch = input_batch.to(device), target_batch.to(device)

            with torch.no_grad():
                logits = model(input_batch)[:, -1, :]  # 마지막 출력 토큰의 로짓
            predicted_labels = torch.argmax(logits, dim=-1)

            num_examples += predicted_labels.shape[0]
            correct_predictions += (predicted_labels == target_batch).sum().item()
        else:
            break
    return correct_predictions / num_examples`, points: [
      "로짓 2개 중 큰 쪽의 인덱스 = 예측 클래스 (소프트맥스 불필요)",
      "`(predicted == target).sum()` 으로 맞힌 개수",
      "`num_batches` 로 일부만 빠르게 평가 가능",
      "`model.eval()` 로 시작 → 훈련 루프에서 다시 `model.train()` 필요",
    ] },
    { type: "code", title: "6.6 분류용 손실 함수 (5장 함수 수정·재사용)", file: "ch06.ipynb", code:
`def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)[:, -1, :]  # 마지막 출력 토큰의 로짓
    loss = torch.nn.functional.cross_entropy(logits, target_batch)
    return loss

# 5장과 동일
def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        # num_batches가 데이터 로더의 배치 수를 초과하는 경우 맞춥니다.
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    return total_loss / num_batches

# 5장과 동일 (6.7절 훈련 함수에서 사용)
def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss`, points: [
      "5장과 다른 곳은 `calc_loss_batch` 의 **`[:, -1, :]` 한 곳**뿐",
      "타깃이 토큰 시퀀스가 아닌 레이블 `(batch,)` 이므로 `flatten` 이 필요 없음",
      "`calc_loss_loader`, `evaluate_model` 은 5장 코드 그대로 (이 장의 `previous_chapters.py` 에는 없으므로 직접 정의)",
    ] },
    { type: "codeout", title: "6.6 미세 튜닝 전 정확도와 손실", file: "ch06.ipynb", code:
`device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

torch.manual_seed(123)
train_accuracy = calc_accuracy_loader(train_loader, model, device, num_batches=10)
val_accuracy = calc_accuracy_loader(val_loader, model, device, num_batches=10)
test_accuracy = calc_accuracy_loader(test_loader, model, device, num_batches=10)
print(f"훈련 정확도: {train_accuracy*100:.2f}%")
print(f"검증 정확도: {val_accuracy*100:.2f}%")
print(f"테스트 정확도: {test_accuracy*100:.2f}%")

with torch.no_grad():
    train_loss = calc_loss_loader(train_loader, model, device, num_batches=5)
    val_loss = calc_loss_loader(val_loader, model, device, num_batches=5)
    test_loss = calc_loss_loader(test_loader, model, device, num_batches=5)
print(f"훈련 손실: {train_loss:.3f}")
print(f"검증 손실: {val_loss:.3f}")
print(f"테스트 손실: {test_loss:.3f}")`, out:
`훈련 정확도: 46.25%
검증 정확도: 45.00%
테스트 정확도: 48.75%

훈련 손실: 2.453
검증 손실: 2.583
테스트 손실: 2.322`, split: 7.8, check: "균형 데이터에서 **50% ≈ 동전 던지기** 수준입니다. 정확도는 미분할 수 없으므로 훈련에는 크로스 엔트로피 손실을 최소화하고, 정확도는 평가 지표로만 사용합니다." },
    { type: "fill", id: "6-2", title: "정밀도·재현율 함수 완성", desc: "스팸 필터는 정상 메시지를 스팸으로 잘못 거르면(False Positive) 치명적입니다. 혼동 행렬 기반 지표 함수를 완성하세요.", code:
`def calc_confusion(data_loader, model, device):
    model.eval()
    tp = fp = tn = fn = 0
    for x, y in data_loader:
        x, y = x.to(device), y.to(device)
        with torch.no_grad():
            pred = torch.argmax(model(x)[:, ____, :], dim=-1)   # (A)
        tp += ((pred == 1) & (y == 1)).sum().item()
        fp += ((pred == 1) & (y == ____)).sum().item()          # (B)
        tn += ((pred == 0) & (y == 0)).sum().item()
        fn += ((pred == ____) & (y == 1)).sum().item()          # (C)
    precision = tp / (____ + 1e-9)                              # (D)
    recall    = tp / (____ + 1e-9)                              # (E)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    return dict(tp=tp, fp=fp, tn=tn, fn=fn,
                precision=precision, recall=recall, f1=f1)

print(calc_confusion(test_loader, model, device))`, hints: ["(A) 분류에 쓰는 토큰 위치", "(B) 스팸이라 예측했지만 실제는?", "(C) 실제 스팸을 놓친 경우의 예측값", "(D) 정밀도 = 스팸 예측 중 진짜 스팸", "(E) 재현율 = 진짜 스팸 중 잡아낸 비율", "6.7절 훈련 **후**에 실행해 결과를 기록하세요 (실습 6-4에서 사용)"],
      answer: "(A) -1  (B) 0  (C) 0  (D) tp + fp  (E) tp + fn\n훈련 후 테스트 세트 300개에서 정확도 약 95.7%이므로 오분류 13개 내외. FP와 FN 중 어느 쪽이 많은지 확인하게 하세요." },

    { type: "section", num: "5", title: "미세 튜닝과 평가", desc: "6.7절 · train_classifier_simple, 손실·정확도 곡선" },
    { type: "code", title: "6.7 train_classifier_simple", file: "ch06.ipynb  (5장 train_model_simple 과 거의 동일)", code:
`def train_classifier_simple(model, train_loader, val_loader, optimizer, device, num_epochs,
                            eval_freq, eval_iter):
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    examples_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()  # 모델을 훈련 모드로 설정
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad() # 이전 배치 반복에서 얻은 손실의 그레이디언트 재설정
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward() # 손실 그레이디언트 계산
            optimizer.step() # 손실 그레이디언트를 사용하여 모델 가중치 업데이트
            examples_seen += input_batch.shape[0] # 새로 추가: 토큰 대신 샘플 추적
            global_step += 1

            if global_step % eval_freq == 0:   # 선택적 평가 단계
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                print(f"에포크 {epoch+1} (Step {global_step:06d}): "
                      f"훈련 손실 {train_loss:.3f}, 검증 손실 {val_loss:.3f}")

        # 각 에포크 후 정확도 계산
        train_accuracy = calc_accuracy_loader(train_loader, model, device, num_batches=eval_iter)
        val_accuracy = calc_accuracy_loader(val_loader, model, device, num_batches=eval_iter)
        print(f"훈련 정확도: {train_accuracy*100:.2f}% | ", end="")
        print(f"검증 정확도: {val_accuracy*100:.2f}%")
        train_accs.append(train_accuracy)
        val_accs.append(val_accuracy)

    return train_losses, val_losses, train_accs, val_accs, examples_seen`, points: [
      "5장과 다른 점 1: 토큰 수 대신 **샘플 수** `examples_seen` 추적",
      "다른 점 2: 에포크마다 텍스트 생성 대신 **정확도** 계산",
      "`evaluate_model` 은 6.6절에서 정의한 5장 함수",
      "`calc_loss_batch` 가 마지막 토큰 로짓을 쓰도록 바뀐 것이 핵심",
    ] },
    { type: "codeout", title: "6.7 미세 튜닝 실행 (5 에포크)", file: "ch06.ipynb", code:
`import time
start_time = time.time()
torch.manual_seed(123)
optimizer = torch.optim.AdamW(
    model.parameters(), lr=5e-5, weight_decay=0.1)

num_epochs = 5
train_losses, val_losses, train_accs, val_accs, \\
    examples_seen = train_classifier_simple(
        model, train_loader, val_loader,
        optimizer, device,
        num_epochs=num_epochs,
        eval_freq=50, eval_iter=5)

end_time = time.time()
print(f"훈련 소요 시간: "
      f"{(end_time - start_time) / 60:.2f}분")`, out:
`에포크 1 (Step 000000): 훈련 2.153, 검증 2.392
에포크 1 (Step 000050): 훈련 0.617, 검증 0.637
에포크 1 (Step 000100): 훈련 0.523, 검증 0.557
훈련 정확도: 70.00% | 검증 정확도: 72.50%
에포크 2 ...
훈련 정확도: 82.50% | 검증 정확도: 85.00%
에포크 3 ...
훈련 정확도: 90.00% | 검증 정확도: 90.00%
에포크 4 (Step 000500): 훈련 0.222, 검증 0.137
훈련 정확도: 100.00% | 검증 정확도: 97.50%
에포크 5 (Step 000600): 훈련 0.083, 검증 0.074
훈련 정확도: 100.00% | 검증 정확도: 97.50%
훈련 소요 시간: 0.50분  (Colab GPU 기준)`, split: 6.0, check: "`model.parameters()` 를 모두 넘겨도 동결된 파라미터는 그레이디언트가 없어 갱신되지 않습니다. 학습률 5e-5는 사전 훈련(4e-4)보다 훨씬 작습니다 — 이미 학습된 지식을 망가뜨리지 않기 위해서입니다." },
    { type: "code", title: "6.7 손실·정확도 곡선과 최종 평가", file: "ch06.ipynb", code:
`import matplotlib.pyplot as plt

def plot_values(epochs_seen, examples_seen, train_values, val_values, label="loss"):
    fig, ax1 = plt.subplots(figsize=(5, 3))
    ax1.plot(epochs_seen, train_values, label=f"Training {label}")
    ax1.plot(epochs_seen, val_values, linestyle="-.", label=f"Validation {label}")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel(label.capitalize())
    ax1.legend()
    ax2 = ax1.twiny()   # 처리한 샘플 수를 위한 두 번째 x축
    ax2.plot(examples_seen, train_values, alpha=0)
    ax2.set_xlabel("Examples seen")
    fig.tight_layout()
    plt.savefig(f"{label}-plot.pdf")
    plt.show()

epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))
examples_seen_tensor = torch.linspace(0, examples_seen, len(train_losses))
plot_values(epochs_tensor, examples_seen_tensor, train_losses, val_losses)

epochs_tensor = torch.linspace(0, num_epochs, len(train_accs))
examples_seen_tensor = torch.linspace(0, examples_seen, len(train_accs))
plot_values(epochs_tensor, examples_seen_tensor, train_accs, val_accs, label="accuracy")

train_accuracy = calc_accuracy_loader(train_loader, model, device)
val_accuracy = calc_accuracy_loader(val_loader, model, device)
test_accuracy = calc_accuracy_loader(test_loader, model, device)
print(f"훈련 정확도: {train_accuracy*100:.2f}%")
print(f"검증 정확도: {val_accuracy*100:.2f}%")
print(f"테스트 정확도: {test_accuracy*100:.2f}%")`, points: [
      "`plot_values`: 5장 `plot_losses` 와 같은 2중 x축 그래프 (에포크 / 처리한 샘플 수)",
      "손실 그래프: 훈련·검증 손실이 함께 감소, 큰 간격 없음 → 과대적합 적음",
      "정확도 그래프: 에포크 4부터 검증 약 97.5% 에서 수렴",
      "전체 데이터 평가 (저장소 노트북 기준): 훈련 97.21% / 검증 97.32% / **테스트 95.67%**",
      "5장과 달리 곡선이 붙어 있는 이유: 사전 훈련 지식 + 소수 층만 학습 + 작은 학습률",
    ] },
    { type: "lab", id: "6-3", title: "무엇을 얼마나 학습시킬까: 동결 전략 비교", goal: "학습 가능한 층의 범위에 따라 정확도·시간·파라미터 수가 어떻게 달라지는지 정량 비교한다",
      steps: ["실험 함수 `run(config)` 작성: 매번 GPT-2를 새로 로드 → 헤드 교체 → 동결 설정 → 3 에포크 훈련 → 테스트 정확도와 시간 반환", "설정 A: 출력 헤드만 학습 / B: 헤드 + 마지막 블록 + final_norm (교재) / C: 마지막 블록 3개 + final_norm + 헤드 / D: 전체", "각 설정의 학습 가능 파라미터 수와 비율(%) 계산", "결과를 표와 막대그래프(정확도, 시간)로 정리", "**패딩 위치 토론**: `[:, -1, :]` 대신 각 샘플의 실제 마지막 토큰 위치를 쓰도록 바꾼 버전을 설정 B로 실행해 비교 (도전)"],
      check: ["4개 설정 모두 완료", "학습 파라미터 비율 표", "정확도-시간 트레이드오프 해석", "(도전) 실제 마지막 토큰 방식 결과"],
      submit: "결과 표 + 그래프 + 해석",
      answer: "학습 파라미터: A 헤드만 1,538개 / B 7,090,946개 (마지막 블록 7,087,872 — qkv_bias=True 라 편향 2,304개 포함 + final_norm 1,536 + 헤드 1,538) / D 124,441,346개(헤드 교체 후 전체). 정확도는 보통 A가 가장 낮고, B·D는 비슷하며 D는 시간·메모리가 가장 큼 (수치는 실행해서 확인). 실제 마지막 토큰 인덱스: lengths = (x != 50256).sum(1) - 1; logits = out[torch.arange(b), lengths]. 단, 메시지에 50256이 원래 없다는 가정." },
    { type: "lab", id: "6-4", title: "오분류 분석과 임계값 조정", goal: "모델이 틀린 메시지를 직접 읽고, 정상 메시지 보호를 위해 판정 임계값을 조정한다",
      steps: ["실습 6-2 함수로 테스트 세트 혼동 행렬과 정밀도·재현율·F1 기록", "오분류된 메시지 원문을 모두 출력해 FP/FN 별로 공통점 분석", "argmax 대신 `softmax(logits)[:, 1] > t` 로 판정하도록 바꾸고 t = 0.5, 0.7, 0.9 비교", "균형 맞추며 버려진 ham 4,078개 전체에 대해 FP 비율 측정 (실제 서비스 상황)", "스팸 필터로 배포한다면 어떤 t를 고를지 근거와 함께 결정"],
      check: ["혼동 행렬 수치", "오분류 사례 분석 3줄 이상", "임계값별 정밀도·재현율 표", "실제 분포(ham 다수)에서의 FP 비율"],
      submit: "분석 보고서 (1쪽)",
      answer: "t를 높이면 정밀도↑ 재현율↓. 실제 서비스는 ham이 87%이므로 FP 비율이 작아도 절대 건수가 커짐 → 정상 메시지 보호를 위해 t를 높게(0.8~0.9) 잡는 근거. 오분류는 짧은 메시지·숫자 포함 정상 메시지 등에서 흔함." },

    { type: "section", num: "6", title: "LLM 스팸 분류기 사용하기", desc: "6.8절 · 새 메시지 분류, 모델 저장과 로드" },
    { type: "codeout", title: "6.8 classify_review 함수", file: "ch06.ipynb", code:
`def classify_review(text, model, tokenizer, device,
                    max_length=None, pad_token_id=50256):
    model.eval()
    input_ids = tokenizer.encode(text)
    supported_context_length = model.pos_emb.weight.shape[0]
    # 너무 긴 시퀀스 자르기
    input_ids = input_ids[:min(max_length, supported_context_length)]
    # 가장 긴 시퀀스로 패딩하기
    input_ids += [pad_token_id] * (max_length - len(input_ids))
    input_tensor = torch.tensor(input_ids, device=device).unsqueeze(0)
    with torch.no_grad():
        logits = model(input_tensor)[:, -1, :]
    predicted_label = torch.argmax(logits, dim=-1).item()
    return "스팸" if predicted_label == 1 else "스팸아님"

text_1 = ("You are a winner you have been specially"
          " selected to receive $1000 cash or a $2000 award.")
text_2 = ("Hey, just wanted to check if we're still on"
          " for dinner tonight? Let me know!")
print(classify_review(text_1, model, tokenizer, device,
      max_length=train_dataset.max_length))
print(classify_review(text_2, model, tokenizer, device,
      max_length=train_dataset.max_length))

torch.save(model.state_dict(), "review_classifier.pth")
model_state_dict = torch.load("review_classifier.pth",
    map_location=device, weights_only=True)
model.load_state_dict(model_state_dict)`, out:
`스팸

스팸아님

<All keys matched successfully>`, split: 8.2, check: "**훈련 때와 같은 길이(120)로 패딩**해야 합니다. 분류에 마지막 위치를 쓰므로 패딩 길이가 달라지면 예측이 바뀔 수 있습니다. 로드할 때는 헤드를 2클래스로 바꾼 모델 구조가 먼저 필요합니다." },
    { type: "lab", id: "6-5", title: "나만의 스팸 판별 CLI 만들기", goal: "저장한 모델을 불러와 터미널에서 메시지를 입력하면 결과와 확률을 출력하는 프로그램을 만든다",
      steps: ["`classify.py` 작성: GPTModel 생성 → `out_head` 2클래스 교체 → `review_classifier.pth` 로드", "`argparse` 로 `--text` 또는 `--file`(한 줄에 메시지 하나) 입력 지원", "결과를 `스팸 (0.97)` 처럼 spam 확률과 함께 출력", "직접 만든 테스트 메시지 10개(영어 스팸 3, 정상 3, 애매한 것 2, 한국어 2) 실행", "한국어 메시지 결과를 해석: 학습 데이터에 없던 언어에서 모델이 어떻게 동작하는가"],
      check: ["`python classify.py --text \"...\"` 동작", "확률 출력", "10개 메시지 결과 표", "한국어 일반화 한계 서술"],
      submit: "`classify.py` + 결과 표",
      answer: "GPT-2 가중치 다운로드 없이도 GPTModel(BASE_CONFIG) 구조 생성 → out_head 교체 → load_state_dict 순서면 충분(state_dict에 모든 가중치 포함). 한국어는 바이트 단위 토큰이라 학습 분포와 달라 예측이 불안정 → 도메인·언어 맞춤 데이터 필요." },
    { type: "trouble", rows: [
      ["`LLVM ERROR: inconsistency in registered CommandLine options` (훈련 중 커널 종료)", "최신 TensorFlow와 PyTorch가 한 프로세스에서 LLVM 충돌", "`gpt_download` (텐서플로) import **전에** `import torch._dynamo` 실행 — 슬라이드 코드에 반영됨"],
      ["`HTTPError` (UCI 다운로드)", "원본 서버 접속 실패", "노트북의 백업 URL 사용(자동), 수동 다운로드"],
      ["`AssertionError: 데이터셋 길이 ... 초과`", "max_length > context_length", "`max_length=1024` 로 자르기"],
      ["`Error(s) in loading state_dict ... size mismatch for out_head`", "헤드 교체 전 모델에 로드", "`model.out_head = nn.Linear(768, 2)` 후 로드"],
      ["정확도가 50% 근처에서 안 오름", "동결 해제 누락 또는 lr 너무 작음", "`requires_grad` 확인, `sum(p.numel() for p in model.parameters() if p.requires_grad)`"],
      ["`CUDA out of memory`", "전체 층 학습(설정 D) 등", "batch_size 4, 또는 동결 범위 확대"],
      ["같은 문장인데 예측이 달라짐", "패딩 길이 불일치", "`max_length=train_dataset.max_length` 유지"],
    ] },
    { type: "quiz", qs: [
      { q: "불균형 데이터(ham 4825, spam 747)에서 정확도만 보면 위험한 이유는?", a: "모두 ham으로 예측해도 86.6%가 나오므로 모델이 스팸을 전혀 못 잡아도 높아 보임" },
      { q: "분류에 마지막 토큰의 출력을 쓰는 이유는?", a: "코잘 어텐션에서 마지막 위치만 앞의 모든 토큰을 참조하기 때문" },
      { q: "출력층을 교체한 뒤 로짓 텐서의 크기(배치 8, 길이 120)는?", a: "(8, 120, 2). 분류에는 [:, -1, :] → (8, 2) 사용" },
      { q: "미세 튜닝 학습률(5e-5)이 사전 훈련(4e-4)보다 작은 이유는?", a: "이미 학습된 일반 지식을 크게 훼손하지 않고 조금씩 조정하기 위해" },
      { q: "마지막 블록만 학습해도 높은 정확도가 나오는 이유는?", a: "하위 층의 일반 언어 표현이 이미 충분히 좋고, 상위 층과 헤드만 작업에 맞게 조정하면 되기 때문" },
      { q: "패딩 토큰으로 50256을 쓰는 이유는?", a: "GPT-2 어휘에 이미 있는 <|endoftext|> 토큰이라 새 토큰을 추가할 필요가 없음" },
    ] },
    { type: "summary", items: [
      "SMS 데이터: 언더샘플링으로 균형, 70/10/20 분할",
      "패딩(50256)으로 길이 120에 맞춘 SpamDataset",
      "출력층 768→2 교체, 마지막 블록·최종 정규화·헤드만 학습",
      "마지막 토큰 로짓으로 손실·정확도 계산",
      "5 에포크 미세 튜닝 → 테스트 정확도 약 95.7%",
      "정밀도·재현율·임계값까지 고려해야 실전 분류기",
    ], next: "7장에서는 출력층을 그대로 두고, 지시-응답 데이터로 GPT-2 medium을 미세 튜닝해 사람의 지시를 따르는 모델을 만듭니다." },
    { type: "homework", items: [
      { h: "추가 실험 보너스", t: ["`Chapter06/02_bonus_additional-experiments` 의 실험 표 읽기", "첫 토큰 vs 마지막 토큰, 문맥 길이, LoRA 등 결과 요약"] },
      { h: "IMDb 감성 분류", t: ["`03_bonus_imdb-classification` 으로 영화 리뷰 감성 분류에 같은 방법 적용", "BERT 계열 결과와 비교"] },
      { h: "웹 UI", t: ["`04_user_interface` (Chainlit)로 스팸 분류기 웹 데모 실행", "실행 화면 캡처"] },
    ] },
    { type: "credits" },
  ],
};
