// 7장 확장: 지시 미세 튜닝 — 개념 해설, 손계산, 단계 그림, 연습문제 (강의용으로 새로 작성)
const M = require("./_math");
const n = 1100, ntr = Math.floor(n * 0.85), nte = Math.floor(n * 0.1), nva = n - ntr - nte;

module.exports = {
  start: [
    { type: "flow", title: "7장 전체 파이프라인", nodes: [{ t: "지시 데이터 1,100개" }, { t: "프롬프트 형식" }, { t: "배치·마스킹" }, { t: "GPT-2 355M 로드" }, { t: "미세 튜닝" }, { t: "응답 생성·평가" }],
      frames: [1, 2, 4, 5].map((i) => ({ hl: i, text: [{ 1: "지시·입력·응답을 하나의 텍스트로 묶는 규칙 (Alpaca 형식)", 2: "길이가 다른 샘플을 묶고, 패딩은 손실에서 제외", 4: "5장의 train_model_simple 을 그대로 재사용", 5: "더 큰 LLM(Llama 3)에게 채점을 맡겨 0~100점" }[i]] })) },
    { type: "cards", title: "사전 훈련 모델 vs 지시 튜닝 모델", cards: [
      { h: "사전 훈련 GPT-2", t: ["'다음에 올 법한 글'을 이어 씀", "질문을 받으면 질문을 더 늘어놓기도 함"] },
      { h: "지시 튜닝 후", t: ["지시를 이해하고 응답 형식으로 답함", "'### Response:' 뒤를 채우는 법을 배움"] },
      { h: "공통점", t: ["모델 구조와 손실(다음 토큰 예측)은 같음", "달라진 것은 데이터 형식뿐"] }] },
  ],
  "S:1": [
    { type: "table", title: "지시 데이터 한 건의 구조", head: ["필드", "예 (설명용으로 새로 만든 문장)", "비고"], colW: [2.2, 6.8, 3.3],
      rows: [["instruction", "Convert the sentence to passive voice.", "무엇을 할지"], ["input", "The chef cooked the meal.", "없을 수도 있음(빈 문자열)"], ["output", "The meal was cooked by the chef.", "정답 응답"]] },
    { type: "cards", title: "프롬프트 형식 비교", cards: [
      { h: "Alpaca 형식 (이 장)", t: ["'Below is an instruction…' 안내문", "### Instruction: / ### Input: / ### Response:", "구분이 명확, 토큰이 조금 더 듦"] },
      { h: "Phi-3 형식", t: ["<|user|> … <|assistant|> …", "짧고 간결", "연습 7.1 에서 비교"] },
      { h: "핵심 원칙", t: ["훈련과 추론에 **같은 형식**을 써야 함", "형식이 다르면 응답 품질이 크게 떨어짐"] }] },
    { type: "deriv", title: "데이터 분할 개수", lines: [
      { eq: `전체 ${n}건`, why: "instruction-data.json" },
      { eq: `훈련 85% = ${ntr}`, why: "int(1100 × 0.85)" },
      { eq: `테스트 10% = ${nte}`, why: "int(1100 × 0.1)" },
      { eq: `검증 나머지 = ${nva}`, why: "남은 샘플" }] },

    { type: "deriv", title: "프롬프트 형식의 토큰 비용 비교 (어림)", lead: "같은 지시·입력·응답을 두 형식으로 만들 때",
      lines: [
        { eq: "Alpaca 안내문 ≈ 20토큰 + 머리말 3개 ≈ 10토큰", why: "고정 비용 ≈ 30토큰" },
        { eq: "Phi-3 태그 <|user|>, <|assistant|> ≈ 몇 토큰", why: "고정 비용이 작음" },
        { eq: "샘플 평균 길이가 짧을수록 형식 비용 비율 ↑", why: "1,100건 데이터의 평균은 수십 토큰" },
        { eq: "→ 짧은 형식이 훈련 시간을 줄일 수 있음", why: "연습 7.1 에서 실제 측정", say: "[강의 대본] 정확한 토큰 수는 tiktoken 으로 직접 세어 보게 합니다." }] },
    { type: "exercise", id: "7-A", title: "형식 함수 만들기", q: ["input 이 비어 있으면 '### Input:' 부분을 생략하는 `format_input(entry)` 의 동작을 설명하고, 빈 input 을 생략하는 이유를 쓰세요."], hint: ["불필요한 토큰"],
      answer: "input 이 있으면 '\\n\\n### Input:\\n' + input 을 붙이고, 없으면 지시문까지만 만듭니다. 빈 섹션은 의미 없는 토큰을 늘리고, 모델이 '빈 입력' 패턴을 학습할 필요를 없애기 위해 생략합니다." },
  ],
  "S:2": [
    { type: "grid", title: "collate 단계 1: 배치 안 최대 길이로 패딩", lead: "샘플 3개 (길이 5, 2, 3), 패딩 ID 50256", data: [[0, 1, 2, 3, 4, 50256], [5, 6, 50256, 50256, 50256, 50256], [7, 8, 9, 50256, 50256, 50256]], rowLabels: ["샘플0", "샘플1", "샘플2"], colLabels: ["0", "1", "2", "3", "4", "5"],
      frames: [{ hl: [[0, 5], [1, 2], [2, 3]], text: ["모든 샘플 끝에 먼저 50256 하나를 붙임 (응답 끝 표시)", "그다음 가장 긴 길이(5+1)에 맞춰 채움"] }, { text: ["배치마다 길이가 다름 → 6장 고정 길이보다 효율적"] }] },
    { type: "grid", title: "collate 단계 2: 입력과 타깃 만들기", data: [[0, 1, 2, 3, 4], [1, 2, 3, 4, 50256], [5, 6, 50256, 50256, 50256], [6, 50256, -100, -100, -100]], rowLabels: ["입력0", "타깃0", "입력1", "타깃1"], colLabels: ["0", "1", "2", "3", "4"],
      frames: [{ hlRow: 1, text: ["타깃 = 입력을 한 칸 민 것 (5장과 같음)"] }, { hl: [[3, 1]], text: ["첫 번째 50256 은 남김 → 모델이 '응답 끝'을 배움"] }, { hl: [[3, 2], [3, 3], [3, 4]], text: ["나머지 패딩은 -100 으로 바꿈", "cross_entropy 의 ignore_index 기본값 = -100 → 손실에서 제외"] }] },
    { type: "deriv", title: "ignore_index 효과 손계산", lead: "위치 3개의 정답 확률 [0.5, 0.2, 0.01], 세 번째는 패딩",
      lines: [
        { eq: `패딩 포함 평균 = ${M.r((-Math.log(0.5) - Math.log(0.2) - Math.log(0.01)) / 3, 3)}`, why: "패딩 예측까지 벌점" },
        { eq: `-100 으로 제외 = ${M.r((-Math.log(0.5) - Math.log(0.2)) / 2, 3)}`, why: "진짜 토큰만 평균" },
        { eq: "→ 패딩이 많을수록 손실이 왜곡되는 문제를 막음", why: "", say: "[강의 대본] 패딩 예측을 잘하는 것은 의미가 없으므로 손실에서 빼야 합니다." }] },
    { type: "bullets", title: "지시 부분도 가릴까? (instruction masking)", bullets: ["기본 구현: 지시+입력+응답 전체에서 손실 계산", "대안: 지시·입력 토큰의 타깃도 -100 → **응답에 대해서만** 학습", "장점: 모델이 '응답 생성'에 집중, 지시 문장을 외우지 않음", "연구 결과는 데이터에 따라 엇갈림 (연습 7.2 에서 직접 비교)", "구현: 프롬프트 길이를 기억해 두고 그 앞 타깃을 -100 으로"] },

    { type: "grid", title: "지시 마스킹을 적용한 타깃 (개념 예)", data: [["지시", "지시", "지시", "입력", "응답", "응답", "끝"], [-100, -100, -100, -100, "r1", "r2", 50256]], rowLabels: ["토큰 역할", "타깃"],
      frames: [{ hl: [[1, 4], [1, 5], [1, 6]], text: ["응답 토큰과 끝 토큰만 손실 계산", "프롬프트 길이를 알아야 함 → 데이터셋에서 함께 저장", "연습 7.2"] }] },
    { type: "exercise", id: "7-B", title: "collate 직접 해 보기", q: ["샘플 [10, 11] 과 [20, 21, 22, 23] 을 pad_token_id=50256, ignore_index=-100 으로 처리할 때 입력·타깃 텐서를 쓰세요."], hint: ["먼저 50256 하나씩 붙이고 최대 길이(5)로 패딩"],
      answer: "입력: [[10, 11, 50256, 50256], [20, 21, 22, 23]] / 타깃: [[11, 50256, -100, -100], [21, 22, 23, 50256]]" },
  ],
  "S:3": [
    { type: "table", title: "왜 355M 모델인가", head: ["모델", "파라미터", "지시 따르기", "CPU 훈련"], colW: [3, 2.8, 3.4, 3.1],
      rows: [["124M", "1.24억", "응답 품질이 낮음", "빠름"], ["355M (이 장)", "3.55억", "간단한 지시는 수행", "느림 (GPU 권장)"], ["774M 이상", "7.7억+", "더 좋음", "노트북에서 어려움"]], note: "메모리가 부족하면 124M 으로 바꿔도 같은 코드로 실습 가능 (품질만 낮아짐)" },
    { type: "grid", title: "미세 튜닝 진행 경향 (예시)", data: [["시작", 3.8, 3.8], ["0.5 에포크", 0.9, 0.9], ["1 에포크", 0.6, 0.7], ["2 에포크", 0.4, 0.7]], colLabels: ["진행", "훈련 손실", "검증 손실"], wide: true, fs: 15,
      frames: [{ hlRow: 1, text: ["처음 수백 스텝에 형식을 빠르게 학습"] }, { hlRow: 3, text: ["검증 손실은 0.7 근처에서 정체", "2 에포크 이상은 과적합 가능성", "값은 설명용 예시 — 직접 기록하세요"] }] },

    { type: "flow", title: "모델 준비 코드 순서", nodes: [{ t: "CHOOSE_MODEL 선택" }, { t: "download_and_load_gpt2" }, { t: "GPTModel(BASE_CONFIG)" }, { t: "load_weights_into_gpt" }, { t: "model.eval() 후 생성 확인" }],
      frames: [{ hl: 1, text: ["models_dir='gpt2' 에 355M 저장 (약 1.4GB)", "5장에서 받은 124M 은 링크로 재사용 가능"] }, { hl: 4, text: ["훈련 전 응답을 기록해 두면 나중에 비교하기 좋음"] }] },
    { type: "bullets", title: "Colab 에서 7장 돌리기 체크리스트", bullets: ["런타임 → T4 GPU 선택", "previous_chapters.py, gpt_download.py, instruction-data.json 을 wget 으로 받기", "`import torch._dynamo` 를 TensorFlow 보다 먼저 (PATCHES.md)", "훈련 후 .pth 와 응답 JSON 을 드라이브로 복사", "Ollama 채점은 로컬 PC 에서 (Colab 은 설치가 번거로움)"] },
    { type: "exercise", id: "7-C", title: "학습 전 응답 관찰", q: ["미세 튜닝 전 GPT-2 355M 에 검증 세트 첫 지시를 넣어 생성하면 어떤 응답이 나오나요? 왜 그런가요?"], hint: ["사전 훈련 목표"],
      answer: "대개 '### Response:' 뒤에 지시문을 되풀이하거나 관련 없는 글을 이어 씁니다. 사전 훈련은 웹 글을 이어 쓰는 법만 배웠고, 지시-응답 형식을 본 적이 없기 때문입니다." },
  ],
  "S:4": [
    { type: "flow", title: "응답만 잘라내기", nodes: [{ t: "generate 출력 전체" }, { t: "입력 프롬프트 길이만큼 제거" }, { t: "'### Response:' 제거" }, { t: "strip()" }],
      frames: [{ hl: 1, text: ["생성 결과에는 프롬프트가 그대로 앞에 붙어 있음", "generated_text[len(input_text):]"] }, { hl: 3, text: ["앞뒤 공백 정리 후 'model_response' 로 저장"] }] },
    { type: "bullets", title: "응답 저장 형식", bullets: ["테스트 데이터 각 항목에 `model_response` 키를 추가", "`instruction-data-with-response.json` 으로 저장 (indent=4)", "모델 가중치는 `gpt2-medium355M-sft.pth` 로 저장 (약 1.4GB)", "다음 단계(평가)는 이 JSON 만 있으면 모델 없이 진행 가능", "실습 결과 공유 시 JSON 만 제출하면 됨"] },

    { type: "table", title: "응답 품질 문제 유형", head: ["유형", "예", "원인 추정"], colW: [2.6, 5.0, 4.7],
      rows: [["반복", "같은 문장을 끝없이", "끝 토큰을 못 배움, 탐욕 디코딩"], ["지시 되풀이", "지시문을 다시 출력", "훈련 부족"], ["형식 붕괴", "새 '### Instruction' 생성", "끝 토큰 미생성"], ["사실 오류", "틀린 수도·단위", "모델 크기·지식 한계"], ["너무 짧음", "한 단어만", "훈련 데이터 응답이 짧음"]] },
    { type: "exercise", id: "7-D", title: "생성 길이 정하기", q: ["max_new_tokens=256 으로 생성할 때 응답이 짧게 끝나는 경우와 끝까지 이어지는 경우는 어떻게 구분되나요?"], hint: ["eos_id=50256"],
      answer: "generate 에 eos_id=50256 을 주면 모델이 응답 끝 토큰을 생성하는 순간 멈춥니다. 끝 토큰을 내지 못하면 256 토큰까지 이어지며 같은 문장을 반복하거나 새 '### Instruction' 을 만들어내기도 합니다." },
  ],
  "S:5": [
    { type: "cards", title: "생성 모델 평가 방법", cards: [
      { h: "벤치마크 (MMLU 등)", t: ["객관식 정답률", "자동, 재현 가능", "자유 응답 품질은 못 봄"] },
      { h: "사람 선호 비교", t: ["두 응답 중 더 좋은 것 선택", "가장 신뢰도 높음", "비용·시간 큼"] },
      { h: "LLM 채점 (이 장)", t: ["더 큰 모델이 0~100 점", "빠르고 저렴", "채점 모델의 편향 주의"] }] },
    { type: "flow", title: "Ollama 로 채점하는 흐름", nodes: [{ t: "ollama serve 실행" }, { t: "채점 프롬프트 작성" }, { t: "POST /api/chat", sub: "localhost:11434" }, { t: "점수 숫자만 추출" }, { t: "평균 점수" }],
      frames: [{ hl: 1, text: ["정답(output)과 모델 응답을 함께 주고", "'숫자만 답하라'고 지시"] }, { hl: 3, text: ["int() 변환 실패 시 건너뜀", "seed·temperature 0 으로 재현성 확보"] }, { hl: 4, text: ["테스트 110개 평균", "실행·버전마다 몇 점씩 차이"] }] },

    { type: "deriv", title: "평균 점수 계산 예", lead: "응답 5개의 채점 결과 [85, 40, 0, 70, 55], 한 개는 숫자 변환 실패",
      lines: [
        { eq: "변환 실패 1건 제외 → 유효 4건", why: "int() 오류 처리" },
        { eq: "합계 = 85 + 40 + 70 + 55 = 250", why: "0점은 실패가 아니라 실제 점수일 수도 있으니 구분" },
        { eq: "평균 = 250 / 4 = 62.5", why: "유효 점수 평균" },
        { eq: "보고 시: '110개 중 108개 채점, 평균 ○○점'", why: "실패 건수도 함께 보고" }] },
    { type: "bullets", title: "Ollama 설치와 확인", bullets: ["WSL2: `curl -fsSL https://ollama.com/install.sh | sh`", "`ollama serve` (다른 터미널) → `ollama run llama3` 로 모델 내려받기(약 4.7GB)", "확인: 파이썬에서 `check_if_running('ollama')` 가 True", "API: `http://localhost:11434/api/chat` 에 JSON POST", "메모리 8GB 이상 권장, 느리면 더 작은 모델(phi3 등)로 대체 가능"] },
    { type: "exercise", id: "7-E", title: "채점 프롬프트 개선", q: ["채점 모델이 숫자 외에 설명을 덧붙여 int() 변환이 실패하는 경우가 있습니다. 프롬프트와 코드 양쪽에서 해결책을 하나씩 제시하세요."], hint: ["정규식"],
      answer: "프롬프트: 'Respond with the integer number only.' 를 마지막에 반복, 예시 형식 제시. 코드: re.search(r'\\d+', text) 로 첫 정수를 추출하고 0~100 범위 검사 후 사용." },
  ],

  "E:1": [
    { type: "grid", title: "지시 데이터 길이 분포 살펴보기 (과제 방법)", data: [["0~50", "", ""], ["51~100", "", ""], ["101~200", "", ""], ["201 이상", "", ""]], colLabels: ["토큰 길이", "샘플 수", "비율"], wide: true, fs: 15,
      frames: [{ text: ["format_input + output 을 tiktoken 으로 세어 표를 채우세요", "대부분 짧은 샘플 → 배치별 동적 패딩이 효율적인 이유", "가장 긴 샘플 길이 = 첫 배치 크기 결정에 영향"] }] },

    { type: "grid", wide: true, title: "Alpaca 형식으로 바꾼 프롬프트 (설명용 예)", data: [["Below is an instruction that describes a task. …", "고정 안내문"], ["### Instruction:", "지시 머리말"], ["Convert the sentence to passive voice.", "instruction"], ["### Input:", "입력 머리말 (input 이 있을 때만)"], ["The chef cooked the meal.", "input"], ["### Response:", "응답 머리말"], ["The meal was cooked by the chef.", "output (훈련 때만 붙임)"]], colLabels: ["텍스트", "역할"],
      frames: [{ hlRow: 5, text: ["추론 때는 여기까지만 넣고 모델이 뒤를 채우게 함"] }, { hlRow: 6, text: ["훈련 때는 정답 응답까지 이어 붙여 다음 토큰 예측으로 학습"] }] },
    { type: "table", title: "지시 데이터 유형 예 (설명용)", head: ["유형", "지시 예", "응답 형태"], colW: [2.4, 5.6, 4.3],
      rows: [["변환", "Rewrite in formal English.", "바뀐 문장"], ["지식", "What is the capital of Italy?", "짧은 사실"], ["분류", "Is this word a noun or verb?", "레이블 한 단어"], ["생성", "Write a short rhyme about rain.", "자유 문장"], ["계산", "Convert 5 km to meters.", "숫자·단위"]] },

    { type: "exercise", id: "7-J", title: "데이터 직접 읽어 보기", q: ["instruction-data.json 에서 무작위 10건을 출력해 ① input 이 비어 있는 비율 ② 응답이 한 단어인 비율 을 세어 보세요.", "이 분포가 미세 튜닝 후 응답 습관에 어떤 영향을 줄까요?"], hint: ["random.sample(data, 10)"],
      answer: "평가: 실제로 센 값과 함께, '짧은 응답이 많으면 모델도 짧게 답하는 경향', 'input 이 없는 지시가 많으면 단독 질문 처리에 익숙해짐' 같은 연결을 설명하면 좋음." },
    { type: "bullets", title: "지시 데이터의 품질이 중요한 이유", bullets: ["모델은 응답의 **형식과 말투**를 그대로 흉내 냄", "틀린 정답이 섞이면 틀린 지식도 학습", "응답 길이 분포가 생성 길이 습관을 결정", "다양한 유형을 섞어야 처음 보는 지시에도 대응", "실무에서는 수만~수백만 건, 이 장은 1,100건으로 원리 학습"] },
  ],
  "E:2": [
    { type: "flow", title: "custom_collate_fn 전체 흐름", vertical: true, nodes: [{ t: "batch_max_length = max(len)+1" }, { t: "각 샘플 + [50256]" }, { t: "최대 길이까지 50256 패딩" }, { t: "inputs = padded[:-1], targets = padded[1:]" }, { t: "targets 의 두 번째 이후 패딩 → -100" }, { t: "allowed_max_length 로 자르기 (선택)" }, { t: "device 로 이동" }],
      frames: [{ hl: 3, h: "한 칸 밀기", text: ["5장과 같은 다음 토큰 예측"] }, { hl: 4, h: "마스킹 규칙", text: ["첫 50256 은 '응답 끝'을 배우도록 남김", "나머지는 손실에서 제외"] }, { hl: 6, h: "왜 collate 안에서 이동?", text: ["DataLoader 가 배치를 만들 때 바로 GPU 로", "partial(custom_collate_fn, device=device)"] }] },

    { type: "deriv", title: "패딩 낭비 비교: 고정 길이 vs 배치별 길이", lead: "배치 8개, 샘플 길이 [30, 42, 25, 60, 33, 28, 51, 40], 전체 최대 길이 256 이라고 가정",
      lines: [
        { eq: "고정 길이 256: 8 × 256 = 2,048 칸", why: "6장 방식" },
        { eq: "배치 최대 61(60+1): 8 × 61 = 488 칸", why: "7장 방식" },
        { eq: "실제 토큰 = 309 + 8 = 317", why: "끝 토큰 포함" },
        { eq: "패딩 비율: 고정 85% → 배치별 35%", why: "계산량 4배 이상 절약" }] },
    { type: "shapes", title: "지시 배치 모양 예", lead: "batch_size=8, 배치마다 길이가 다름", flow: [{ op: "inputs", shape: "[8, 61]" }, { op: "targets", shape: "[8, 61]" }, { op: "model(inputs)", shape: "[8, 61, 50257]" }, { op: "cross_entropy", shape: "스칼라 (-100 제외)" }],
      points: ["다음 배치는 [8, 76] 처럼 길이가 다를 수 있음", "allowed_max_length=1024 로 문맥 길이 초과 방지"] },
    { type: "exercise", id: "7-G", title: "ignore_index 확인 실험", q: ["로짓 [3, 2] 와 타깃 [0, 1, 1] 로 cross_entropy 를 구한 뒤, 세 번째 타깃을 -100 으로 바꾸면 결과가 앞의 두 개만으로 계산한 값과 같은지 확인하는 코드를 쓰세요."], hint: ["슬라이드 7.3 예제 변형"],
      answer: "logits = torch.tensor([[-1., 1.], [-0.5, 1.5], [-0.5, 1.5]]); t = torch.tensor([0, 1, -100]); F.cross_entropy(logits, t) == F.cross_entropy(logits[:2], t[:2]) → 같은 값." },
  ],
  "E:3": [
    { type: "deriv", title: "355M 모델 메모리 어림", lines: [
      { eq: "파라미터 ≈ 4.06억 (가중치 공유 없음)", why: "355M 은 공유 기준 이름" },
      { eq: "float32 가중치 ≈ 1.5 GB", why: "× 4바이트" },
      { eq: "+ 기울기 1.5 GB + AdamW 3 GB", why: "훈련 시" },
      { eq: "≈ 6 GB + 활성화", why: "CPU RAM 16GB 이상 또는 GPU 권장", say: "[강의 대본] 노트북 메모리가 8GB 이하라면 124M 으로 실습하고, 355M 은 Colab 을 쓰도록 안내합니다." }] },

    { type: "exercise", id: "7-K", title: "124M 으로 비교 실험", q: ["CHOOSE_MODEL 을 124M 으로 바꿔 같은 설정으로 훈련하고, 355M 결과와 ① 훈련 시간 ② 최종 검증 손실 ③ 테스트 응답 3개 를 비교하세요."], hint: ["BASE_CONFIG 갱신 필요"],
      answer: "예상: 124M 이 2~3배 빠르지만 검증 손실이 더 높고, 응답의 사실 정확도·형식 준수가 떨어짐. 실제 값은 직접 기록." },
    { type: "table", title: "훈련 설정", head: ["항목", "값", "이유"], colW: [3, 2.6, 6.7],
      rows: [["학습률", "0.00005", "사전 훈련 지식 보존"], ["weight_decay", "0.1", "과적합 억제"], ["에포크", "2", "작은 데이터, 과적합 전 정지"], ["batch_size", "8", "메모리와 속도 절충"], ["eval_freq / eval_iter", "5 / 5", "자주, 가볍게 평가"]] },
    { type: "bullets", title: "훈련 중 생성 샘플로 진행 확인", bullets: ["`start_context = format_input(val_data[0])`", "초반: 지시문을 되풀이하거나 엉뚱한 텍스트", "1 에포크 무렵: '### Response:' 뒤에 짧은 답을 쓰기 시작", "2 에포크: 대부분 형식에 맞는 응답", "형식은 빨리 배우지만 내용의 정확도는 모델 크기에 크게 좌우"] },
  ],
  "E:4": [
    { type: "grid", wide: true, title: "응답 비교 표 만들기 (설명용 예)", data: [["Name the opposite of 'cold'.", "hot", "The opposite of cold is hot."], ["Convert 2 kilograms to grams.", "2000 grams", "2 kilograms is 2000 grams."], ["Write a synonym for 'quick'.", "fast", "A synonym for quick is slow."]], colLabels: ["지시", "정답", "모델 응답(예)"],
      frames: [{ hlRow: 1, text: ["표현은 달라도 내용이 맞으면 좋은 응답"] }, { hlRow: 2, text: ["형식은 맞지만 내용이 틀린 경우", "→ 사람이든 LLM 이든 '내용'을 채점해야 함"] }] },

    { type: "flow", title: "테스트 세트 전체 응답 생성 루프", nodes: [{ t: "for entry in tqdm(test_data)" }, { t: "format_input(entry)" }, { t: "generate(max_new_tokens=256, eos_id=50256)" }, { t: "응답 부분만 잘라 저장" }, { t: "JSON 파일로 기록" }],
      frames: [{ hl: 2, text: ["110개 × 최대 256 토큰 → CPU 에서 수십 분 걸릴 수 있음", "GPU 권장, 중간 저장으로 끊김 대비"] }, { hl: 4, text: ["모델 없이도 평가 단계를 다시 실행할 수 있게 분리"] }] },
    { type: "exercise", id: "7-H", title: "직접 채점해 보기", q: ["테스트 응답 10개를 골라 직접 0~100 점으로 채점하고, 이후 Llama 3 점수와 비교하세요. 차이가 큰 항목은 왜 그럴까요?"], hint: ["채점 기준 먼저 정하기"],
      answer: "평가: 채점 기준 명시, 사람·LLM 점수 차이 분석(예: LLM 이 길고 그럴듯한 응답에 후한 경향, 사실 오류를 놓침), 개선 방안(기준 예시 포함 프롬프트, 여러 번 채점 평균)." },
  ],
  "E:5": [
    { type: "grid", wide: true, title: "채점 프롬프트 구성", data: [["Given the input `{format_input(entry)}`", "원래 지시"], ["and correct output `{entry['output']}`", "정답"], ["score the model response `{model_response}`", "채점 대상"], ["on a scale from 0 to 100 …", "척도"], ["Respond with the integer number only.", "출력 형식 강제"]], colLabels: ["프롬프트 조각", "역할"],
      frames: [{ hlRow: 1, text: ["정답을 함께 주면 채점이 훨씬 일관됨 (참조 기반 평가)"] }, { hlRow: 4, text: ["숫자만 받아야 자동 집계 가능"] }] },

    { type: "grid", wide: true, title: "채점 결과 정리 양식", data: [["0~19", "", "형식 붕괴·무관한 응답"], ["20~49", "", "일부 맞음"], ["50~79", "", "대체로 맞음"], ["80~100", "", "정답과 같은 수준"]], colLabels: ["점수 구간", "개수", "대표 특징"],
      frames: [{ text: ["평균 하나보다 분포가 더 많은 정보를 줌", "구간별 대표 예시를 1개씩 골라 보고서에 첨부"] }] },
    { type: "table", title: "평균 점수 해석 감각 (예시)", head: ["모델", "평균 점수 범위(예)", "해석"], colW: [4, 3.6, 4.7],
      rows: [["미세 튜닝 전 355M", "매우 낮음", "형식을 모름"], ["이 장의 미세 튜닝 355M", "40~50점대", "간단한 지시는 수행"], ["더 큰 모델 + 더 많은 데이터", "더 높음", "실무 수준에 가까워짐"]], note: "점수는 채점 모델·버전·시드에 따라 달라지는 예시 범위입니다. 자신의 결과를 기록하세요." },
    { type: "bullets", title: "LLM 채점의 한계", bullets: ["채점 모델의 지식 범위를 넘는 문제는 정확히 못 매김", "긴 응답, 자신 있는 말투에 후한 경향", "프롬프트 표현에 따라 점수가 흔들림", "같은 계열 모델끼리 서로 후하게 평가할 수 있음", "대책: 사람 표본 검증, 여러 채점 모델·여러 번 평균"] },

    { type: "deriv", title: "채점 요청 한 건의 구조 (API)", lines: [
      { eq: "url = 'http://localhost:11434/api/chat'", why: "로컬 Ollama 서버" },
      { eq: "data = {model, messages:[{role:'user', content}], options}", why: "채팅 형식 요청" },
      { eq: "options = {seed: 123, temperature: 0, num_ctx: 2048}", why: "재현성과 문맥 길이" },
      { eq: "응답은 줄 단위 JSON 스트림 → message.content 를 이어 붙임", why: "query_model 함수가 처리" }] },
    { type: "exercise", id: "7-I", title: "채점 재현성", q: ["같은 응답을 Llama 3 로 5번 채점했더니 점수가 조금씩 다릅니다. 재현성을 높이는 설정과 방법은?"], hint: ["seed, temperature, num_ctx"],
      answer: "요청 options 에 seed 고정, temperature 0 설정(슬라이드 코드에 포함), 같은 모델 버전 사용. 그래도 차이가 있으면 여러 번 채점해 평균·중앙값 사용." },

    { type: "bullets", title: "7장 자기 점검 질문", bullets: ["훈련과 추론의 프롬프트 형식이 같아야 하는 이유는?", "collate 에서 첫 번째 50256 을 남기는 이유는?", "-100 의 의미는?", "응답 추출 시 무엇을 잘라내나?", "LLM 채점의 장점과 한계 각각 하나는?"] },

    { type: "flow", title: "7장 실습 체크", nodes: [{ t: "데이터·형식" }, { t: "collate" }, { t: "미세 튜닝" }, { t: "평가" }],
      frames: [{ hl: 1, text: ["실습 7-B 손계산과 코드 결과 일치 확인"] }, { hl: 3, text: ["평균 점수와 구간 분포를 함께 보고"] }] },
  ],
  end: [

    { type: "cards", title: "7장에서 꼭 기억할 세 가지", cards: [
      { h: "형식", t: ["훈련과 추론의 프롬프트 형식을 똑같이"] },
      { h: "마스킹", t: ["패딩은 -100 으로 손실에서 제외", "첫 끝 토큰은 남겨 '멈추는 법'을 학습"] },
      { h: "평가", t: ["자유 응답은 자동 지표가 어려움", "LLM 채점 + 사람 검증"] }] },
    { type: "exercise", id: "7-L", title: "개념 확인", q: ["다음 문장 중 틀린 것을 고르고 고치세요.", "① 지시 튜닝은 출력층을 새로 만든다 ② collate 는 배치마다 길이를 맞춘다 ③ ignore_index=-100 인 위치는 기울기에 영향을 주지 않는다 ④ LLM 채점은 정답을 함께 주면 더 일관된다"], hint: ["6장과 헷갈리기 쉬운 것"],
      answer: "①이 틀림: 지시 튜닝은 출력층(어휘 50,257)을 그대로 두고 다음 토큰 예측으로 학습합니다. 출력층 교체는 6장 분류 미세 튜닝." },
    { type: "table", title: "6장과 7장 비교", head: ["", "6장 분류", "7장 지시"], colW: [2.6, 4.8, 4.9],
      rows: [["출력층", "Linear(768, 2) 로 교체", "그대로 (어휘 50,257)"], ["손실 위치", "마지막 토큰 하나", "모든 위치 (패딩 제외)"], ["패딩", "고정 길이 120", "배치별 동적 + -100"], ["모델", "124M, 일부만 학습", "355M, 전체 학습"], ["평가", "정확도", "LLM 채점 점수"]] },

    { type: "flow", title: "LLM 개발 전체 단계 되돌아보기", nodes: [{ t: "데이터 준비", sub: "2장" }, { t: "구조 구현", sub: "3·4장" }, { t: "사전 훈련", sub: "5장" }, { t: "분류 튜닝", sub: "6장" }, { t: "지시 튜닝", sub: "7장" }, { t: "평가", sub: "7.8" }],
      frames: [{ hl: 2, text: ["실무에서는 이 단계가 비용의 대부분", "이 과목은 공개 가중치로 대신함"] }, { hl: 4, text: ["채팅 모델의 출발점", "다음 단계: 선호도 튜닝"] }] },
    { type: "table", title: "다음 단계 학습 로드맵", head: ["주제", "핵심", "어디서"], colW: [3, 5.4, 3.9],
      rows: [["DPO", "선호 응답 쌍으로 직접 최적화", "Chapter07/04 보너스"], ["LoRA", "적은 파라미터로 미세 튜닝", "부록 E"], ["양자화", "4·8비트로 메모리 절약", "외부 라이브러리"], ["RAG", "검색 결과를 프롬프트에 넣어 사실성 향상", "별도 학습"], ["평가 벤치마크", "MMLU, MT-Bench 등", "별도 학습"]] },
    { type: "bullets", title: "이후에 공부할 것", bullets: ["선호도 튜닝(DPO, RLHF): 더 좋은 응답을 고르도록 학습 — 보너스 `Chapter07/04_preference-tuning-with-dpo`", "LoRA 등 파라미터 효율 튜닝 (부록 E)", "더 큰 공개 모델(Llama, Qwen 등)에 같은 원리 적용", "데이터셋 생성: LLM 으로 지시 데이터 합성 — `Chapter07/05_dataset-generation`", "사용자 인터페이스: `Chapter07/06_user_interface`"] },

    { type: "flow", title: "7장 복습: 지시를 따르는 모델까지", nodes: [{ t: "Alpaca 형식" }, { t: "동적 패딩 + -100" }, { t: "355M 미세 튜닝" }, { t: "응답 추출" }, { t: "LLM 채점" }],
      frames: [{ hl: 1, text: ["배치마다 길이 맞추기, 패딩은 손실 제외"] }, { hl: 4, text: ["정답과 함께 0~100점, 평균과 분포로 보고"] }] },
    { type: "bullets", title: "과목을 마치며", bullets: ["2장: 텍스트를 숫자로", "3장: 토큰끼리 정보를 주고받는 어텐션", "4장: 블록을 쌓아 GPT 구조", "5장: 다음 토큰 예측으로 훈련, GPT-2 가중치", "6·7장: 분류기와 지시 응답 모델로 미세 튜닝", "이 흐름은 최신 LLM 에도 그대로 적용됨"] },
    { type: "exercise", id: "7-F", title: "종합: 나만의 지시 데이터 50개", level: "종합", q: ["직접 쓴 지시-응답 50개(한 가지 주제, 예: 파이썬 문법 질문)를 만들어 기존 훈련 데이터에 추가하고 1 에포크 미세 튜닝하세요.", "추가 전후 해당 주제 질문 5개의 응답을 비교하세요."], hint: ["같은 JSON 형식", "테스트 질문은 훈련에 넣지 않기"],
      answer: "평가: 데이터 형식 일관성, 훈련/테스트 분리, 전후 응답 비교의 구체성, 개선이 없거나 나빠진 경우의 원인 분석(데이터 양, 품질, 과적합)." },
  ],
};
