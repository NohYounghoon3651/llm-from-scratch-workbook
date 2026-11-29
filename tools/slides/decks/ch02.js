module.exports = {
  title: "2장 텍스트 데이터 다루기", short: "2장 텍스트 데이터 다루기",
  slides: [
    { type: "cover", kicker: "CHAPTER 2 · 실습 워크북", title: "텍스트 데이터\n다루기", subtitle: "텍스트 → 토큰 → 토큰 ID → 입력-타깃 쌍 → 임베딩 벡터로 이어지는 데이터 파이프라인을 직접 구현합니다", meta: "교재: 2장 (2.1~2.8)  |  노트북: Chapter02/01_main-chapter-code/ch02.ipynb  |  소요: 4시간 (2회차)", chips: ["토큰화", "토큰 ID", "BPE", "슬라이딩 윈도", "임베딩"], hi: 0 },
    { type: "cards", title: "학습 목표", tag: { text: "목표", kind: "concept" }, cards: [
      { h: "토크나이저 구현", t: "정규식으로 텍스트를 쪼개고 어휘사전으로 **인코드/디코드**하는 클래스를 만든다" },
      { h: "BPE 이해", t: "GPT-2의 **바이트 페어 인코딩**이 모르는 단어를 처리하는 방식을 설명한다" },
      { h: "데이터 로더", t: "슬라이딩 윈도로 **입력-타깃 쌍**을 만드는 `Dataset`·`DataLoader`를 구현한다" },
      { h: "임베딩", t: "토큰 임베딩 + 위치 임베딩으로 LLM 입력 텐서 `(batch, tokens, dim)`을 만든다" },
    ] },
    { type: "steps", title: "이 장의 전체 파이프라인", steps: [
      { h: "원시 텍스트", t: ["`the-verdict.txt`", "20,479 문자"] },
      { h: "토큰화", t: ["단어·구두점 단위로 분리", "2.2절"] },
      { h: "토큰 ID", t: ["어휘사전으로 정수 변환", "2.3~2.5절"] },
      { h: "입력-타깃 쌍", t: ["슬라이딩 윈도", "타깃 = 입력을 한 칸 이동", "2.6절"] },
      { h: "임베딩", t: ["토큰 + 위치 임베딩", "`(8, 4, 256)` 텐서", "2.7~2.8절"] },
    ], foot: "이 장의 최종 산출물인 `create_dataloader_v1` 과 임베딩 코드는 5장 사전 훈련에서 그대로 재사용됩니다." },
    { type: "code", lang: "bash", title: "실습 준비: 노트북과 데이터", code:
`# 로컬 (WSL2)
$ source ~/llm/.venv/bin/activate
(.venv) $ mkdir -p ~/llm/my-labs/ch02 && cd ~/llm/my-labs/ch02
(.venv) $ cp ~/llm/llm-from-scratch-workbook/Chapter02/01_main-chapter-code/ch02.ipynb .
(.venv) $ cp ~/llm/llm-from-scratch-workbook/Chapter02/01_main-chapter-code/the-verdict.txt .
(.venv) $ code .        # 또는 jupyter lab

# Colab: colab.research.google.com/github/NohYounghoon3651/llm-from-scratch-workbook/blob/main/Chapter02/01_main-chapter-code/ch02.ipynb
#  → 노트북 안의 다운로드 셀이 the-verdict.txt 를 자동으로 받아 줌`, points: [
      "원본을 복사해서 실습하므로 저장소는 깨끗하게 유지됩니다",
      "`the-verdict.txt` 는 이디스 워튼의 단편 소설(퍼블릭 도메인)입니다",
      "이 장은 GPU가 필요 없습니다",
      "새 셀을 추가해 실험할 때는 셀 위에 `# [실습 2-x]` 주석을 달아 두세요",
    ] },

    { type: "section", num: "1", title: "단어 임베딩과 토큰화", desc: "2.1 ~ 2.2절 · 왜 숫자로 바꿔야 하는가, 정규식으로 토큰 나누기" },
    { type: "bullets", title: "왜 임베딩이 필요한가", lead: "신경망은 문자열을 직접 계산할 수 없습니다. 텍스트를 **연속적인 실수 벡터**로 바꿔야 합니다.", bullets: [
      "**임베딩**: 단어·이미지·문서 같은 이산적 데이터를 실수 벡터 공간의 점으로 매핑하는 것",
      "비슷한 의미의 단어는 벡터 공간에서 가까이 위치하도록 학습된다",
      "Word2Vec 같은 별도 모델로 미리 학습할 수도 있지만, **LLM은 임베딩을 모델의 일부로 함께 학습**한다",
      "임베딩 차원은 모델마다 다르다: GPT-2 small **768**, GPT-3 175B **12,288**",
      "이 장에서는 시각화를 위해 3차원, 실습용으로 256차원 임베딩을 사용한다",
    ], side: { title: "직관 그림", text: ["2차원에 투영하면 ", "- '독수리·참새·비둘기' 가 한 무리", "- '독일·프랑스·한국' 이 한 무리", "- '길었다·짧았다' 가 한 무리", "로 모입니다. 실제 LLM 임베딩은 수백~수천 차원입니다."] } },
    { type: "codeout", title: "2.2 원본 텍스트 불러오기", desc: "토큰화 실습에 사용할 단편 소설을 읽어 문자 수를 확인합니다.", file: "ch02.ipynb", code:
`import os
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
print(raw_text[:99])`, out:
`총 문자 개수: 20479
I HAD always thought Jack Gisburn rather
a cheap genius--though a good fellow
enough--so it was no`, check: "`encoding=\"utf-8\"` 를 빼면 Windows 환경에서 `UnicodeDecodeError` 가 날 수 있습니다. 파일을 열 때는 항상 인코딩을 명시하는 습관을 들이세요." },
    { type: "codeout", title: "2.2 정규식으로 단계별 토큰화", desc: "공백만으로 나누면 구두점이 단어에 붙습니다. 정규식 패턴을 점점 개선해 봅니다.", file: "ch02.ipynb", split: 7.4, code:
`import re
text = "Hello, world. This, is a test."

# ① 공백 기준 분리 (공백도 보존)
result = re.split(r'(\\s)', text)
print(result)

# ② 쉼표·마침표도 분리
result = re.split(r'([,.]|\\s)', text)

# ③ 빈 문자열·공백 항목 제거
result = [item for item in result if item.strip()]
print(result)

# ④ 더 많은 구두점과 '--' 처리
text = "Hello, world. Is this-- a test?"
result = re.split(r'([,.:;?_!"()\\']|--|\\s)', text)
result = [item.strip() for item in result if item.strip()]
print(result)`, out:
`① ['Hello,', ' ', 'world.', ' ',
   'This,', ' ', 'is', ' ', 'a',
   ' ', 'test.']

③ ['Hello', ',', 'world', '.',
   'This', ',', 'is', 'a', 'test',
   '.']

④ ['Hello', ',', 'world', '.',
   'Is', 'this', '--', 'a',
   'test', '?']`, check: "정규식의 괄호 `( )` 는 **캡처 그룹**이라서 구분자 자체도 결과 리스트에 남습니다. 괄호를 빼면 어떻게 달라지는지 직접 확인해 보세요." },
    { type: "codeout", title: "2.2 소설 전체 토큰화", file: "ch02.ipynb", code:
`preprocessed = re.split(r'([,.:;?_!"()\\']|--|\\s)', raw_text)
preprocessed = [item.strip() for item in preprocessed
                if item.strip()]
print(preprocessed[:30])
print(len(preprocessed))`, out:
`['I', 'HAD', 'always', 'thought',
 'Jack', 'Gisburn', 'rather', 'a',
 'cheap', 'genius', '--', 'though',
 'a', 'good', 'fellow', 'enough',
 '--', 'so', 'it', 'was', 'no',
 'great', 'surprise', 'to', 'me',
 'to', 'hear', 'that', ',', 'in']
4690`, check: "공백을 토큰에서 제거하는 것은 설계 선택입니다. 파이썬 코드처럼 **들여쓰기가 의미를 갖는 텍스트**라면 공백을 남겨야 합니다. GPT-2의 BPE는 공백을 토큰에 포함합니다(2.5절)." },

    { type: "section", num: "2", title: "토큰 ID와 특수 토큰", desc: "2.3 ~ 2.4절 · 어휘사전, SimpleTokenizerV1/V2, <|unk|> 와 <|endoftext|>" },
    { type: "codeout", title: "2.3 어휘사전 만들기", desc: "고유한 토큰을 알파벳 순으로 정렬해 정수 ID를 부여합니다.", file: "ch02.ipynb", code:
`all_words = sorted(set(preprocessed))
vocab_size = len(all_words)
print(vocab_size)

vocab = {token: integer
         for integer, token in enumerate(all_words)}

for i, item in enumerate(vocab.items()):
    print(item)
    if i >= 5:
        break`, out:
`1130
('!', 0)
('"', 1)
("'", 2)
('(', 3)
(')', 4)
(',', 5)`, check: "어휘사전은 **문자열 → 정수** 딕셔너리입니다. 디코딩을 위해서는 반대 방향인 **정수 → 문자열** 딕셔너리도 필요합니다. 다음 슬라이드의 `int_to_str` 를 보세요." },
    { type: "code", title: "2.3 SimpleTokenizerV1 클래스", file: "ch02.ipynb", code:
`class SimpleTokenizerV1:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i:s for s,i in vocab.items()}

    def encode(self, text):
        preprocessed = re.split(r'([,.:;?_!"()\\']|--|\\s)', text)
        preprocessed = [
            item.strip() for item in preprocessed if item.strip()
        ]
        ids = [self.str_to_int[s] for s in preprocessed]
        return ids

    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])
        # 구둣점 문자 앞의 공백을 삭제합니다.
        text = re.sub(r'\\s+([,.?!"()\\'])', r'\\1', text)
        return text`, points: [
      "`encode`: 텍스트 → 토큰 리스트 → **ID 리스트**",
      "`decode`: ID → 토큰 → 공백으로 이어 붙인 뒤, 구두점 앞 공백 제거",
      "`re.sub` 의 `\\1` 은 첫 번째 캡처 그룹(구두점)으로 치환한다는 뜻",
      "어휘사전에 없는 단어가 들어오면 `KeyError` 발생 → V2에서 해결",
    ] },
    { type: "codeout", title: "2.3 인코드와 디코드 실행", file: "ch02.ipynb", code:
`tokenizer = SimpleTokenizerV1(vocab)

text = """"It's the last he painted, you know,"
           Mrs. Gisburn said with pardonable pride."""
ids = tokenizer.encode(text)
print(ids)

print(tokenizer.decode(ids))

# 어휘사전에 없는 단어가 있으면? (의도된 오류)
tokenizer.encode("Hello, do you like tea?")   # KeyError 발생`, out:
`[1, 56, 2, 850, 988, 602, 533, 746,
 5, 1126, 596, 5, 1, 67, 7, 38, 851,
 1108, 754, 793, 7]

" It' s the last he painted, you know,"
Mrs. Gisburn said with pardonable pride.

KeyError: 'Hello'`, check: "디코드 결과가 원문과 **완전히 같지는 않습니다** (`It' s`). 정규식 분리 과정에서 정보가 손실되었기 때문입니다. 어떤 정보가 사라졌는지 적어 보세요." },
    { type: "table", title: "2.4 특수 문맥 토큰", lead: "어휘사전 끝에 특별한 의미를 가진 토큰을 추가해 모르는 단어와 문서 경계를 표현합니다.", head: ["토큰", "의미", "사용 모델"], colW: [2.6, 6.0, 3.5], rows: [
      ["`<|unk|>`", "어휘사전에 없는 단어(unknown)를 대신함", "SimpleTokenizerV2 (교육용)"],
      ["`<|endoftext|>`", "서로 다른 문서·텍스트의 경계. 학습 시 여러 문서를 이어 붙일 때 사용", "GPT-2, GPT-3 (ID 50256)"],
      ["`[BOS]`", "시퀀스 시작(beginning of sequence)", "일부 모델"],
      ["`[EOS]`", "시퀀스 끝(end of sequence)", "일부 모델"],
      ["`[PAD]`", "배치 내 길이를 맞추기 위한 패딩", "일부 모델 (GPT-2는 `<|endoftext|>` 로 대신)"],
    ], note: "GPT-2는 `<|unk|>` 를 쓰지 않습니다. 대신 BPE로 모든 단어를 하위 단어(subword)로 쪼개 처리합니다." },
    { type: "code", title: "2.4 SimpleTokenizerV2: 모르는 단어 처리", file: "ch02.ipynb", code:
`all_tokens = sorted(list(set(preprocessed)))
all_tokens.extend(["<|endoftext|>", "<|unk|>"])
vocab = {token:integer for integer,token in enumerate(all_tokens)}
print(len(vocab.items()))          # 1132

class SimpleTokenizerV2:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = { i:s for s,i in vocab.items()}

    def encode(self, text):
        preprocessed = re.split(r'([,.:;?_!"()\\']|--|\\s)', text)
        preprocessed = [item.strip() for item in preprocessed if item.strip()]
        preprocessed = [
            item if item in self.str_to_int
            else "<|unk|>" for item in preprocessed
        ]
        ids = [self.str_to_int[s] for s in preprocessed]
        return ids

    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])
        text = re.sub(r'\\s+([,.:;?!"()\\'])', r'\\1', text)
        return text`, points: [
      "V1과의 차이는 `encode` 의 **리스트 컴프리헨션 한 줄**뿐",
      "어휘사전에 없으면 `<|unk|>` 로 치환",
      "어휘사전 크기 1130 → **1132** (특수 토큰 2개 추가)",
      "`<|endoftext|>` 는 ID 1130, `<|unk|>` 는 1131",
    ] },
    { type: "codeout", title: "2.4 V2 실행 결과", file: "ch02.ipynb", code:
`tokenizer = SimpleTokenizerV2(vocab)

text1 = "Hello, do you like tea?"
text2 = "In the sunlit terraces of the palace."
text = " <|endoftext|> ".join((text1, text2))
print(text)

print(tokenizer.encode(text))
print(tokenizer.decode(tokenizer.encode(text)))`, out:
`Hello, do you like tea? <|endoftext|>
In the sunlit terraces of the palace.

[1131, 5, 355, 1126, 628, 975, 10,
 1130, 55, 988, 956, 984, 722, 988,
 1131, 7]

<|unk|>, do you like tea? <|endoftext|>
In the sunlit terraces of the <|unk|>.`, check: "`Hello` 와 `palace` 가 `<|unk|>` 로 바뀌어 **원래 단어를 복원할 수 없습니다**. 실제 LLM이 BPE를 쓰는 이유가 바로 이것입니다." },
    { type: "lab", id: "2-1", title: "나만의 텍스트로 어휘사전 만들기", goal: "다른 텍스트에서도 V2 토크나이저가 동작하는지 확인하고 어휘사전 커버리지를 측정한다",
      steps: ["프로젝트 구텐베르크 등에서 영어 퍼블릭 도메인 텍스트 1편을 받아 `my_text.txt` 로 저장", "앞 80%로 어휘사전을 만들고 V2 토크나이저 생성", "뒤 20%를 인코딩해 `<|unk|>` 비율(%)을 계산", "the-verdict 어휘사전으로 같은 텍스트를 인코딩했을 때의 비율과 비교", "결과를 표와 2~3문장 해석으로 정리"],
      check: ["`<|unk|>` 비율을 소수점 둘째 자리까지 계산", "두 어휘사전의 크기 비교", "어휘사전이 작을수록 unk가 늘어남을 설명"],
      submit: "`lab2-1.ipynb` (결과 표 포함)",
      answer: "unk_ratio = ids.count(tokenizer.str_to_int['<|unk|>']) / len(ids)\nthe-verdict(1132 토큰) 어휘로는 다른 소설에서 unk 비율이 보통 20~40%로 매우 높게 나옵니다. 단어 수준 어휘사전의 근본 한계 → BPE의 필요성." },

    { type: "section", num: "3", title: "바이트 페어 인코딩 (BPE)", desc: "2.5절 · GPT-2가 사용하는 tiktoken 토크나이저" },
    { type: "bullets", title: "BPE는 어떻게 모르는 단어를 처리할까", lead: "BPE는 **자주 함께 등장하는 문자(바이트) 쌍을 반복적으로 병합**해 하위 단어 어휘사전을 만듭니다.", bullets: [
      "시작: 모든 개별 문자(바이트)가 어휘사전에 있음 → 어떤 문자열도 표현 가능",
      "학습: 가장 빈번한 인접 쌍을 하나의 새 토큰으로 병합, 원하는 어휘 크기가 될 때까지 반복",
      "결과: 자주 쓰는 단어는 **토큰 1개**, 드문 단어는 **여러 하위 단어 토큰**",
      "GPT-2 어휘사전 크기: **50,257** (`<|endoftext|>` 가 마지막 ID 50256)",
      "앞에 붙은 공백도 토큰의 일부: `' tea'` 와 `'tea'` 는 다른 토큰",
      "`tiktoken` 라이브러리는 Rust로 구현되어 매우 빠름",
    ], side: { title: "병합 예시 (개념)", dark: true, text: ["`l o w` `l o w e r` `n e w e s t`", "→ 빈번한 쌍 `e s` 병합 → `es`", "→ `es t` 병합 → `est`", "→ `l o` 병합 → `lo` ...", "BPE를 직접 구현하는 보너스 노트북: `Chapter02/05_bpe-from-scratch`"] } },
    { type: "codeout", title: "2.5 tiktoken으로 GPT-2 토크나이저 사용", file: "ch02.ipynb", code:
`import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")

text = (
    "Hello, do you like tea? <|endoftext|> In the sunlit terraces"
     "of someunknownPlace."
)

integers = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
print(integers)

strings = tokenizer.decode(integers)
print(strings)`, out:
`[15496, 11, 466, 345, 588, 8887, 30,
 220, 50256, 554, 262, 4252, 18250,
 8812, 2114, 1659, 617, 34680, 27271,
 13]

Hello, do you like tea? <|endoftext|>
In the sunlit terracesof
someunknownPlace.`, check: "`someunknownPlace` 처럼 사전에 없는 단어도 **원문 그대로 복원**됩니다. `allowed_special` 을 지정하지 않으면 `<|endoftext|>` 가 포함된 텍스트에서 오류가 납니다." },
    { type: "lab", id: "2-2", title: "BPE 탐험: 단어가 어떻게 쪼개질까", goal: "BPE가 단어를 하위 단어로 분해하는 방식을 관찰하고 규칙성을 찾는다",
      steps: ["아래 단어를 각각 인코딩하고 토큰별로 디코딩해 출력 (`[tokenizer.decode([i]) for i in ids]`)", "- `tokenization`, `Tokenization`, ` tokenization` (앞 공백 차이)", "- `ChatGPT`, `PyTorch`, `WSL2`, `Kubernetes`", "- 본인 이름 영문 표기와 학번 숫자", "- 한국어 `토큰화`, 이모지 `🤖`", "각 경우 토큰 개수를 표로 정리하고 패턴 3가지를 찾아 서술"],
      check: ["대소문자·앞 공백에 따라 토큰이 달라짐을 확인", "숫자가 어떤 단위로 쪼개지는지 관찰", "한국어·이모지가 바이트 단위로 쪼개져 깨진 문자로 보이는 이유 설명"],
      submit: "결과 표 + 관찰한 패턴 3가지",
      answer: "관찰 포인트: (1) 흔한 영어 단어는 1토큰, 앞 공백 포함 여부로 ID가 다름 (2) 대문자로 시작하면 다른 분할 (3) 한국어는 UTF-8 3바이트 글자가 바이트 단위로 쪼개져 단일 토큰 디코딩 시 '�'로 보임. 전체를 디코딩하면 복원됨. → GPT-2는 영어 중심 어휘사전이라 한국어 처리 효율이 낮음." },

    { type: "section", num: "4", title: "슬라이딩 윈도로 데이터 샘플링", desc: "2.6절 · 다음 토큰 예측을 위한 입력-타깃 쌍과 PyTorch DataLoader" },
    { type: "codeout", title: "2.6 입력-타깃 쌍의 원리", desc: "타깃은 입력을 **오른쪽으로 한 칸 이동**한 것입니다. 각 위치마다 '여기까지 보고 다음 토큰 맞히기' 과제가 생깁니다.", file: "ch02.ipynb", code:
`enc_text = tokenizer.encode(raw_text)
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
          tokenizer.decode([desired]))`, out:
`5145
x: [290, 4920, 2241, 287]
y:      [4920, 2241, 287, 257]

 and ---->  established
 and established ---->  himself
 and established himself ---->  in
 and established himself in ---->  a`, check: "문맥 길이 4인 시퀀스 1개에서 **예측 과제 4개**가 동시에 만들어집니다. 3장의 코잘 마스크가 이 구조를 가능하게 합니다." },
    { type: "code", title: "2.6 GPTDatasetV1 클래스", file: "ch02.ipynb", code:
`import torch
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
        return self.input_ids[idx], self.target_ids[idx]`, points: [
      "`Dataset` 을 상속하고 `__len__`, `__getitem__` 두 메서드만 구현하면 됨 (부록 A.6)",
      "`max_length`: 한 샘플의 토큰 수 (= 문맥 길이)",
      "`stride`: 윈도를 이동하는 간격",
      "- stride = max_length → 겹침 없음",
      "- stride < max_length → 샘플끼리 겹침 (과대적합 위험 증가)",
      "샘플 개수 = `len(range(0, N - max_length, stride))`",
    ] },
    { type: "code", title: "2.6 create_dataloader_v1 함수", file: "ch02.ipynb", code:
`def create_dataloader_v1(txt, batch_size=4, max_length=256,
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

    return dataloader`, points: [
      "`batch_size`: 한 번에 묶어 처리할 샘플 수",
      "`shuffle=True`: 에포크마다 샘플 순서를 섞음 (훈련용)",
      "`drop_last=True`: 마지막 배치가 작으면 버림 → 손실값 급변 방지",
      "`num_workers=0`: 메인 프로세스에서 로딩 (노트북·Windows에서 안전)",
      "**5장에서 이 함수를 그대로 import** 해서 사용합니다",
    ] },
    { type: "codeout", title: "2.6 데이터 로더 동작 확인", file: "ch02.ipynb", code:
`dataloader = create_dataloader_v1(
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
print("입력:\\n", inputs[:3])
print("타깃:\\n", targets[:3])`, out:
`[tensor([[  40,  367, 2885, 1464]]),
 tensor([[ 367, 2885, 1464, 1807]])]
[tensor([[ 367, 2885, 1464, 1807]]),
 tensor([[2885, 1464, 1807, 3619]])]

입력:
 tensor([[   40,   367,  2885,  1464],
        [ 1807,  3619,   402,   271],
        [10899,  2138,   257,  7026]])
타깃:
 tensor([[  367,  2885,  1464,  1807],
        [ 3619,   402,   271, 10899],
        [ 2138,   257,  7026, 15632]])`, check: "stride=1일 때 두 번째 배치는 첫 번째 배치를 **한 칸 민 것**이고, stride=4일 때는 배치 안의 행끼리 **겹치지 않습니다**." },
    { type: "lab", id: "2-3", title: "stride와 batch_size 실험", goal: "샘플 수·배치 수를 공식으로 예측하고 실제 값과 비교한다",
      steps: ["N=5145 토큰일 때 아래 4가지 설정의 **샘플 수와 배치 수를 먼저 손으로 계산**", "- (max_length=4, stride=1, batch=8), (4, 4, 8)", "- (256, 128, 4), (256, 256, 2)", "`len(dataloader.dataset)` 와 `len(dataloader)` 로 실제 값 확인", "`drop_last=False` 로 바꾸면 배치 수가 어떻게 변하는지 확인", "stride를 줄이면 생기는 장단점을 3줄로 정리"],
      check: ["4개 설정 모두 예측값 = 실제값", "샘플 수 공식 `ceil((N - L) / S)` 를 사용", "drop_last 차이를 설명"],
      submit: "예측·실측 비교표",
      answer: "샘플 수 = len(range(0, N-L, S)) = ceil((N-L)/S)\n(4,1): 5141개 → batch8: 642(drop_last) / 643\n(4,4): ceil(5141/4)=1286 → 160 / 161\n(256,128): ceil(4889/128)=39 → batch4: 9 / 10\n(256,256): ceil(4889/256)=20 → batch2: 10 / 10\n장점: 데이터 활용↑, 단점: 중복 샘플로 과대적합·연산량↑" },
    { type: "fill", id: "2-4", title: "슬라이딩 윈도 직접 구현", desc: "PyTorch 없이 순수 파이썬으로 입력-타깃 쌍을 만드는 함수를 완성하세요.", code:
`import math

def make_pairs(token_ids, max_length, stride):
    inputs, targets = [], []
    for i in range(0, ____________, stride):     # (A)
        inputs.append(token_ids[i : ____________])   # (B)
        targets.append(token_ids[____________ : i + max_length + 1])  # (C)
    return inputs, targets

ids = list(range(10))          # [0, 1, ..., 9]
x, y = make_pairs(ids, max_length=3, stride=2)
print(x)   # 기대: [[0,1,2],[2,3,4],[4,5,6],[6,7,8]]
print(y)   # 기대: [[1,2,3],[3,4,5],[5,6,7],[7,8,9]]

# (D) 위 결과에서 샘플 개수를 공식으로 계산하면?
n_samples = ____________`, hints: ["(A) 마지막 윈도의 타깃이 리스트 범위를 넘지 않아야 함", "(B) 입력은 i부터 max_length개", "(C) 타깃은 입력을 오른쪽으로 1칸 이동", "(D) `math.ceil` 사용", "직접 실행해 기대 출력과 일치하는지 확인하세요"],
      answer: "(A) len(token_ids) - max_length\n(B) i + max_length\n(C) i + 1\n(D) math.ceil((len(ids) - 3) / 2) = 4" },

    { type: "section", num: "5", title: "토큰 임베딩과 위치 임베딩", desc: "2.7 ~ 2.8절 · nn.Embedding, 위치 정보 추가, 최종 입력 텐서" },
    { type: "codeout", title: "2.7 임베딩 층은 '룩업 테이블'", desc: "`nn.Embedding(vocab_size, dim)` 은 (어휘 크기 × 차원) 가중치 행렬에서 **ID번째 행을 꺼내는** 층입니다.", file: "ch02.ipynb", code:
`input_ids = torch.tensor([2, 3, 5, 1])

vocab_size = 6
output_dim = 3

torch.manual_seed(123)
embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
print(embedding_layer.weight)

print(embedding_layer(torch.tensor([3])))

print(embedding_layer(input_ids))`, out:
`Parameter containing:
tensor([[ 0.3374, -0.1778, -0.1690],
        [ 0.9178,  1.5810,  1.3010],
        [ 1.2753, -0.2010, -0.1606],
        [-0.4015,  0.9666, -1.1481],
        [-1.1589,  0.3255, -0.6315],
        [-2.8400, -0.7849, -1.4096]],
       requires_grad=True)

tensor([[-0.4015,  0.9666, -1.1481]])  ← 3번 행

tensor([[ 1.2753, -0.2010, -0.1606],  ← 2
        [-0.4015,  0.9666, -1.1481],  ← 3
        [-2.8400, -0.7849, -1.4096],  ← 5
        [ 0.9178,  1.5810,  1.3010]]) ← 1`, check: "임베딩 가중치는 처음엔 무작위이고, **LLM 훈련 중에 함께 학습**됩니다. 원-핫 벡터 × 가중치 행렬과 결과가 같습니다(실습 2-5)." },
    { type: "bullets", title: "2.8 왜 위치 임베딩이 필요한가", lead: "토큰 임베딩만 쓰면 같은 토큰 ID는 **어느 위치에 있든 같은 벡터**가 됩니다. 셀프 어텐션은 순서를 모르기 때문에 위치 정보를 따로 넣어야 합니다.", bullets: [
      "**절대 위치 임베딩**: 위치 0, 1, 2… 마다 고유한 벡터를 더함 → GPT 계열이 사용",
      "**상대 위치 임베딩**: 토큰 사이의 거리를 표현 → 학습 때보다 긴 시퀀스에 일반화가 쉬움",
      "원조 트랜스포머는 사인·코사인 함수로 고정된 위치 인코딩을 사용",
      "GPT-2는 위치 임베딩도 학습 가능한 `nn.Embedding` 으로 구현",
      "최종 입력 = 토큰 임베딩 + 위치 임베딩 (같은 차원이라 원소별 덧셈)",
    ], side: { title: "예시", text: ["`The cat sat on the mat` 에서 두 `the` 는 같은 토큰 ID", "토큰 임베딩: 동일", "위치 임베딩: 위치 0 vs 4 → 서로 다름", "합: 서로 다른 입력 벡터"] } },
    { type: "shapes", title: "2.8 최종 입력 텐서 만들기: 크기 추적", lead: "batch=8, max_length=4, output_dim=256 설정에서 각 단계의 텐서 크기입니다.", flow: [
      { op: "데이터 로더", shape: "inputs\n(8, 4)" },
      { op: "토큰 임베딩", shape: "Embedding(50257,256)\n→ (8, 4, 256)" },
      { op: "위치 임베딩", shape: "Embedding(4,256)\narange(4) → (4, 256)" },
      { op: "브로드캐스팅 덧셈", shape: "(8,4,256)+(4,256)\n→ (8, 4, 256)" },
      { op: "LLM 입력", shape: "input_embeddings\n(8, 4, 256)" },
    ], points: [
      "위치 임베딩은 배치마다 같으므로 `(4, 256)` 하나를 만들어 **8개 샘플 모두에 브로드캐스팅**",
      "`torch.arange(max_length)` = `[0, 1, 2, 3]` → 위치 ID",
      "토큰 임베딩 파라미터 수: 50,257 × 256 ≈ **1,287만 개** / 위치 임베딩: 4 × 256 = 1,024개",
      "4장 `GPTModel` 의 첫 부분 `tok_emb`, `pos_emb` 가 바로 이 코드입니다",
    ] },
    { type: "code", title: "2.8 토큰 + 위치 임베딩 코드", file: "ch02.ipynb", code:
`vocab_size = 50257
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
print(input_embeddings.shape)                     # torch.Size([8, 4, 256])`, points: [
      "모든 출력 크기를 주석으로 적어 두었습니다. 실행해서 같은지 확인하세요",
      "`context_length` 보다 긴 입력이 들어오면 위치 임베딩에서 `IndexError` 발생",
      "→ 4장 텍스트 생성 함수가 입력을 `context_size` 로 자르는 이유",
    ] },
    { type: "lab", id: "2-5", title: "임베딩 = 원-핫 × 행렬 증명", goal: "임베딩 층이 원-핫 인코딩 후 선형 변환과 수학적으로 같음을 코드로 확인한다",
      steps: ["`torch.manual_seed(123)` 후 `nn.Embedding(6, 3)` 생성", "같은 가중치를 갖는 `nn.Linear(6, 3, bias=False)` 생성: `linear.weight = nn.Parameter(emb.weight.T.detach())`", "ID `[2, 3, 5, 1]` 을 `torch.nn.functional.one_hot(ids, 6).float()` 로 변환", "`emb(ids)` 와 `linear(onehot)` 결과를 `torch.allclose` 로 비교", "어휘 크기가 50,257일 때 원-핫 방식이 비효율적인 이유를 연산량으로 설명"],
      check: ["`allclose` 결과 True", "가중치 전치(.T)가 필요한 이유 설명", "원-핫 방식의 메모리·연산 낭비 설명"],
      submit: "`lab2-5.ipynb`",
      answer: "nn.Linear는 y = x W^T 이므로 weight 크기가 (out, in)=(3,6). Embedding weight는 (6,3) → 전치 필요. 원-핫 방식은 (batch*seq) × 50257 × dim 곱셈을 하지만 대부분 0이라 낭비, 임베딩은 인덱싱만 하므로 O(dim). 보너스 노트북 ch02/03_bonus_embedding-vs-matmul 참고." },
    { type: "lab", id: "2-6", title: "종합: 나만의 데이터 파이프라인", goal: "2장 전체를 하나의 재사용 가능한 모듈 `my_data.py` 로 정리한다",
      steps: ["`GPTDatasetV1`, `create_dataloader_v1` 를 `my_data.py` 파일로 옮김", "`build_input_embeddings(txt, batch_size, max_length, stride, emb_dim)` 함수 추가: 첫 배치의 입력 임베딩 텐서 반환", "실습 2-1에서 고른 텍스트로 `batch_size=4, max_length=16, emb_dim=64` 실행", "출력 텐서 크기, 토큰 임베딩·위치 임베딩 파라미터 수를 출력", "노트북에서 `from my_data import ...` 로 불러와 재실행"],
      check: ["`(4, 16, 64)` 크기 출력", "모듈 import 방식으로 동작", "파라미터 수 = 50257×64 + 16×64"],
      submit: "`my_data.py` + 실행 노트북",
      answer: "파라미터 수: 3,216,448 + 1,024 = 3,217,472. 5장에서는 저장소의 previous_chapters.py가 같은 역할을 합니다. 직접 만든 모듈을 써도 됩니다." },
    { type: "trouble", rows: [
      ["`KeyError: 'Hello'`", "V1 토크나이저 어휘사전에 없는 단어", "V2 사용 또는 tiktoken 사용"],
      ["`ValueError: Encountered text corresponding to disallowed special token`", "`<|endoftext|>` 가 텍스트에 포함", "`encode(text, allowed_special={\"<|endoftext|>\"})`"],
      ["`AssertionError: 토큰화된 입력의 개수는...`", "텍스트가 max_length보다 짧음", "max_length를 줄이거나 텍스트를 늘림"],
      ["`IndexError: index out of range in self`", "위치 ID가 context_length 이상", "입력 길이 ≤ context_length 확인"],
      ["`RuntimeError: ... DataLoader worker`", "Windows/노트북에서 num_workers>0", "`num_workers=0`"],
      ["tiktoken 첫 실행이 느리거나 실패", "BPE 파일 다운로드 필요 (네트워크)", "인터넷 연결 확인, 한 번 받으면 캐시됨"],
    ] },
    { type: "quiz", qs: [
      { q: "`max_length=256, stride=128` 이면 인접 샘플은 몇 토큰이 겹칠까요?", a: "128 토큰" },
      { q: "GPT-2 어휘사전 크기와 `<|endoftext|>` 의 ID는?", a: "50,257개, ID 50256 (마지막 ID)" },
      { q: "BPE 토크나이저에서 `<|unk|>` 토큰이 필요 없는 이유는?", a: "개별 바이트까지 어휘사전에 있어 어떤 단어도 하위 단어/바이트 조합으로 표현 가능하기 때문" },
      { q: "`token_embeddings (8,4,256)` + `pos_embeddings (4,256)` 덧셈이 가능한 원리는?", a: "브로드캐스팅: (4,256)이 배치 차원으로 8번 복제된 것처럼 계산됨" },
      { q: "입력 `[40, 367, 2885, 1464]` 의 타깃은 무엇과 같아야 할까요?", a: "다음 토큰을 포함해 한 칸 이동한 `[367, 2885, 1464, 1807]`" },
      { q: "임베딩 층의 가중치는 언제 정해지나요?", a: "무작위로 초기화된 뒤 LLM 훈련(역전파) 과정에서 다른 가중치와 함께 학습됨" },
    ] },
    { type: "summary", items: [
      "텍스트 → 토큰 → ID: 정규식 토크나이저와 어휘사전으로 직접 구현",
      "특수 토큰 `<|unk|>`, `<|endoftext|>` 로 미지어·문서 경계 표현",
      "GPT-2 BPE(tiktoken)는 모르는 단어를 하위 단어로 분해 (어휘 50,257)",
      "슬라이딩 윈도: 타깃 = 입력을 한 칸 이동, stride로 겹침 조절",
      "`nn.Embedding` 은 ID로 행을 꺼내는 학습 가능한 룩업 테이블",
      "최종 입력 = 토큰 임베딩 + 위치 임베딩 → `(batch, tokens, dim)`",
    ], next: "3장에서는 이 입력 임베딩을 받아 '어떤 토큰에 주목할지' 계산하는 셀프 어텐션을 단계별로 구현합니다." },
    { type: "homework", items: [
      { h: "BPE 직접 구현 (도전)", t: ["보너스 노트북 `Chapter02/05_bpe-from-scratch` 를 따라 작은 말뭉치로 BPE 학습", "병합 규칙 상위 20개 출력"] },
      { h: "한국어 토크나이저 비교", t: ["같은 한국어 문장 5개를 GPT-2 tiktoken과 `cl100k_base` 인코딩으로 토큰 수 비교", "어휘사전 설계가 다국어 성능에 미치는 영향 서술"] },
      { h: "데이터 로더 직관", t: ["보너스 `04_bonus_dataloader-intuition` 실행", "숫자 시퀀스로 입력-타깃 관계를 그림으로 설명"] },
    ] },
    { type: "credits" },
  ],
};
