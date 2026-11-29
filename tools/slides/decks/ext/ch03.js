// 3장 확장: 개념 해설, 손계산, 단계 그림, 연습문제, 강의 대본 (모든 설명은 강의용으로 새로 작성)
const M = require("./_math");
const X = M.inputs, Wd = M.words;
const q2 = X[1];
const scores2 = X.map((x) => M.dot(x, q2));
const w2 = M.softmax(scores2);
const ctx2 = [0, 1, 2].map((j) => X.reduce((s, x, i) => s + w2[i] * x[j], 0));
const S = M.matmul(X, M.T(X));
const A = S.map(M.softmax);
// 작은 가중치 행렬 예 (손계산용, d_in=3 → d_out=2)
const Wq = [[0.2, 0.4], [0.1, 0.3], [0.5, 0.2]], Wk = [[0.3, 0.1], [0.4, 0.2], [0.1, 0.5]], Wv = [[0.6, 0.2], [0.1, 0.7], [0.3, 0.3]];
const Q = M.matmul(X, Wq), K = M.matmul(X, Wk), V = M.matmul(X, Wv);
const Sk = M.matmul(Q, M.T(K)), Ssc = M.scale(Sk, 1 / Math.sqrt(2));
const Aw = Ssc.map(M.softmax);
const masked = Ssc.map((row, i) => row.map((x, j) => (j > i ? -Infinity : x)));
const Am = masked.map(M.softmax);
const Z = M.matmul(Am, V);
const lbl = Wd;

module.exports = {
  start: [
    { type: "bullets", title: "이 장을 시작하기 전에: 왜 3장이 핵심인가", lead: "GPT의 계산 대부분은 **어텐션**과 **피드포워드** 두 가지입니다. 이 장에서 어텐션을 손으로 계산하고, 코드로 옮기고, 클래스로 완성합니다.",
      bullets: ["2장의 결과물: 토큰마다 하나씩 있는 **임베딩 벡터** (모양 `[배치, 토큰 수, 임베딩 차원]`)", "3장의 결과물: 같은 모양의 **문맥 벡터** — 각 토큰이 문장 전체를 참고해 다시 표현된 벡터", "4장에서 이 장의 `MultiHeadAttention` 클래스를 그대로 가져다 GPT 블록을 만듭니다", "따라서 이 장의 클래스가 틀리면 4~7장 전체가 틀립니다 — 모양 확인을 습관으로"],
      side: { title: "이 장의 4단계", text: ["① 가중치 없는 어텐션", "② 학습 가능한 Q·K·V", "③ 미래를 가리는 코잘 마스크", "④ 여러 헤드를 합친 멀티 헤드"] },
      notes: "[강의 대본] 3장은 과목 전체에서 가장 중요한 장입니다. 칠판에 '입력 임베딩 → 문맥 벡터' 화살표를 그리고, 모양이 바뀌지 않는다는 점을 강조합니다. 학생에게 '같은 모양이면 무엇이 달라진 걸까?'라고 묻고 답은 이 장 끝에서 확인하자고 합니다." },
    { type: "table", title: "이 장에서 쓰는 기호 정리", lead: "수식과 코드에서 같은 대상을 다른 이름으로 부릅니다. 처음에 한 번 맞춰 둡니다.",
      head: ["기호", "코드 이름", "뜻", "예제 크기"], colW: [1.6, 2.6, 5.4, 2.7],
      rows: [["x⁽ⁱ⁾", "`inputs[i]`", "i번째 토큰의 입력 임베딩", "3"], ["ω", "`attn_scores`", "어텐션 점수 (정규화 전, 내적 값)", "6×6"], ["α", "`attn_weights`", "어텐션 가중치 (소프트맥스 후, 행 합 1)", "6×6"], ["z⁽ⁱ⁾", "`context_vec`", "i번째 토큰의 문맥 벡터", "d_out"], ["W_q, W_k, W_v", "`W_query` …", "쿼리·키·값 투영 행렬", "d_in×d_out"], ["d_k", "`keys.shape[-1]`", "키 벡터 차원 (스케일링에 사용)", "2 또는 64"], ["h", "`num_heads`", "헤드 수", "2, 12"]],
      notes: "[강의 대본] 기호표는 장 내내 다시 돌아올 기준표입니다. ω(오메가)는 점수, α(알파)는 확률처럼 합이 1인 가중치, z는 결과입니다. 학생이 헷갈리면 이 슬라이드로 돌아오라고 안내합니다." },
  ],
  "S:1": [
    { type: "flow", title: "번역 문제로 보는 긴 시퀀스의 어려움", lead: "단어를 하나씩 바꾸면 번역이 틀립니다. 문장 전체를 보고 순서를 바꿔야 합니다.",
      nodes: [{ t: "원문 전체 읽기", sub: "입력 시퀀스" }, { t: "의미 요약", sub: "중간 표현" }, { t: "어순 결정", sub: "문법 규칙" }, { t: "번역문 생성", sub: "출력 시퀀스" }],
      frames: [{ hl: 0, text: ["독일어 → 영어처럼 어순이 다른 언어는 **단어 대 단어 번역이 불가능**합니다", "모델은 먼저 문장 전체를 '읽고' 기억해야 합니다"], say: "[강의 대본] 예를 들어 독일어는 동사가 문장 끝에 오는 경우가 많습니다. 단어 순서대로 번역하면 의미가 무너집니다. 그래서 '전체를 읽는 단계'가 필요합니다." },
        { hl: 1, text: ["RNN 인코더는 읽은 내용을 **하나의 은닉 상태**에 계속 덮어씁니다", "문장이 길어질수록 앞부분 정보가 흐려집니다"], say: "[강의 대본] 은닉 상태는 고정 크기 벡터입니다. 단어 100개를 읽어도 같은 크기 벡터 하나에 압축해야 하니 정보 손실이 생깁니다." },
        { hl: 2, text: ["디코더는 그 **마지막 은닉 상태 하나만** 보고 번역을 시작합니다", "앞쪽 단어를 다시 볼 방법이 없습니다"], say: "[강의 대본] 이것이 '병목'입니다. 디코더가 원문 전체를 직접 다시 볼 수 있다면 좋겠다 — 이것이 어텐션의 출발점입니다." },
        { hl: 3, text: ["해결책: 출력 단어를 만들 때마다 **입력의 모든 위치를 다시 보고**, 관련 높은 위치에 가중치를 주자", "→ 바다나우 어텐션(2014) → 셀프 어텐션(2017)"], say: "[강의 대본] 어텐션은 '필요할 때마다 원문을 다시 펼쳐 본다'는 아이디어입니다. 다음 슬라이드에서 이를 셀프 어텐션으로 일반화합니다." }] },
    { type: "cards", title: "어텐션의 세 가지 직관", cards: [
      { h: "검색", t: ["질문(쿼리)으로 문서(키)를 찾고 내용(값)을 가져옴", "관련도가 높을수록 많이 가져옴"] },
      { h: "가중 평균", t: ["모든 토큰 벡터의 평균을 내되", "관련 있는 토큰에 더 큰 비중"] },
      { h: "동적 연결", t: ["입력에 따라 매번 달라지는 연결 강도", "고정된 가중치 행렬과의 차이"] }],
      notes: "[강의 대본] 세 직관은 모두 같은 계산을 다르게 표현한 것입니다. 이 장에서는 '가중 평균' 관점으로 시작해 3.4절에서 '검색' 관점(Q, K, V)으로 확장합니다. 동적 연결이라는 점이 일반 선형층과 가장 큰 차이입니다." },
    { type: "exercise", id: "3-A", title: "어텐션이 필요한 문장 찾기", q: ["다음 문장에서 **it** 이 가리키는 단어를 맞히려면 어떤 단어를 함께 봐야 하나요?", "\"The animal didn't cross the street because **it** was too tired.\"", "\"The animal didn't cross the street because **it** was too wide.\""], hint: ["tired 는 생물의 상태, wide 는 사물의 성질", "it 하나의 벡터가 문장 전체를 참고해야 하는 이유를 설명해 보세요"],
      answer: "첫 문장의 it → animal(피곤함은 동물의 상태), 둘째 문장의 it → street(넓음은 길의 성질). 마지막 형용사 한 단어가 지시 대상을 바꾸므로, it 의 표현은 문장 전체(특히 animal, street, tired/wide)를 참고해야 합니다. 셀프 어텐션은 it 위치에서 다른 모든 위치와의 관련도를 계산해 이를 해결합니다.", notes: "1~2분 짝 토론 후 답을 공유합니다." },
  ],
  "S:2": [
    { type: "grid", title: "입력 임베딩 6개를 표로 보기", lead: "6개 토큰 × 3차원. 이 장의 손계산은 모두 이 표에서 출발합니다.", data: X, rowLabels: Wd, colLabels: ["dim 0", "dim 1", "dim 2"], fmt: 2,
      side: ["실제 GPT-2는 768차원이지만 원리는 같습니다", "**journey**(2번째 행)를 쿼리로 삼아 계산을 따라갑니다", "journey 와 starts 의 벡터가 비슷하다는 점을 기억해 두세요"],
      notes: "[강의 대본] 이 숫자들은 예시를 위해 정한 작은 임베딩입니다. 2번째 행 journey 를 쿼리로 쓰겠습니다. 학생에게 'journey 와 가장 비슷해 보이는 행은?'이라고 묻고 starts 를 찾게 합니다." },
    { type: "deriv", title: "점곱(내적) 직접 계산: journey · 각 토큰", lead: `쿼리 q = journey = ${M.fmt(q2, 2)}`,
      lines: X.map((x, i) => ({ eq: `ω₂${i + 1} = q·x⁽${i + 1}⁾ = ${M.r(scores2[i], 4).toFixed(4)}`, why: `${Wd[i]}: ${x.map((v, k) => `${q2[k]}×${v}`).join(" + ")}`, say: `[강의 대본] ${Wd[i]} 와의 내적입니다. 원소끼리 곱해 더합니다. 값이 클수록 두 벡터가 같은 방향을 가리킵니다.` })) },
    { type: "formula", title: "소프트맥스: 점수를 확률처럼 바꾸기", eqs: [{ eq: "αᵢ = exp(ωᵢ) / Σⱼ exp(ωⱼ)", note: "모든 값이 양수, 합은 1" }, { eq: "softmax(ω + c) = softmax(ω)", note: "상수를 빼도 결과 같음 → 수치 안정화" }],
      vars: [["ωᵢ", "i번째 어텐션 점수"], ["exp", "지수 함수: 큰 점수를 더 크게 키움"], ["Σ", "모든 토큰에 대한 합"], ["αᵢ", "어텐션 가중치 (0~1)"]],
      bullets: ["단순 나눗셈 정규화는 **음수 점수**를 처리하지 못합니다", "exp 는 차이를 증폭 → 가장 관련 높은 토큰이 두드러짐", "파이토치 `torch.softmax` 는 최댓값을 빼고 계산해 넘침(overflow)을 막음"],
      notes: "[강의 대본] 소프트맥스는 이 과목에서 수십 번 등장합니다. 핵심 성질 두 가지: 합이 1, 그리고 상수 이동에 불변. 두 번째 성질 덕분에 큰 수를 넣어도 안전하게 계산할 수 있습니다." },
    { type: "deriv", title: "소프트맥스 손계산: journey 의 어텐션 가중치", lead: `점수 ω₂ = ${M.fmt(scores2, 4)}`,
      lines: [
        { eq: `exp(ω) = ${M.fmt(scores2.map(Math.exp), 3)}`, why: "각 점수에 지수 함수 적용", say: "[강의 대본] 계산기나 파이썬으로 exp 를 구합니다. 모두 양수가 되었습니다." },
        { eq: `Σ exp = ${M.r(scores2.map(Math.exp).reduce((a, b) => a + b), 4)}`, why: "분모 = 모두 더한 값", say: "[강의 대본] 분모는 여섯 값의 합입니다." },
        { eq: `α₂ = ${M.fmt(w2, 4)}`, why: "각 값을 합으로 나눔", say: "[강의 대본] 결과가 슬라이드 코드의 출력과 같은지 비교하게 합니다." },
        { eq: `Σ α₂ = ${M.r(w2.reduce((a, b) => a + b), 4)}`, why: "합이 1인지 확인", say: "[강의 대본] 합이 1이면 가중 평균을 낼 준비가 된 것입니다." },
        { eq: `가장 큰 가중치: ${Wd[w2.indexOf(Math.max(...w2))]} (${M.r(Math.max(...w2), 4)})`, why: "journey 와 가장 관련 높은 토큰", say: "[강의 대본] 자기 자신 또는 비슷한 벡터 starts 가 가장 큽니다. 내적은 자기 자신과 클 수밖에 없다는 점도 짚습니다." }] },
    { type: "deriv", title: "문맥 벡터 z⁽²⁾ = 가중치로 섞은 입력", lead: "z⁽²⁾ = Σᵢ α₂ᵢ · x⁽ⁱ⁾  — 차원마다 따로 가중 평균",
      lines: [0, 1, 2].map((j) => ({ eq: `z⁽²⁾[${j}] = ${M.r(ctx2[j], 4).toFixed(4)}`, why: `dim ${j}: ${X.map((x, i) => `${M.r(w2[i], 2)}×${x[j]}`).join(" + ")}`, say: `[강의 대본] ${j}번째 차원은 각 토큰의 ${j}번째 값을 가중치로 섞은 것입니다.` }))
        .concat([{ eq: `z⁽²⁾ = ${M.fmt(ctx2, 4)}`, why: "슬라이드 코드 출력과 비교", say: "[강의 대본] journey 의 원래 임베딩과 비교하면 starts 쪽으로 조금 끌려간 것을 볼 수 있습니다. 문맥을 반영했다는 뜻입니다." }]) },
    { type: "grid", title: "모든 토큰 쌍의 점수 행렬 S = X·Xᵀ", lead: "행 = 쿼리 토큰, 열 = 비교 대상 토큰. 한 번의 행렬 곱으로 36개 내적을 모두 계산합니다.", data: M.round2(S, 4), rowLabels: lbl, colLabels: lbl, fmt: 4,
      frames: [{ hlRow: 1, text: ["2번째 행 = 앞에서 손으로 구한 journey 점수", "행렬 곱 한 번 = for 문 두 번"], say: "[강의 대본] 2행이 앞의 손계산과 같은지 확인합니다." },
        { hl: [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5]], text: ["대각선 = 자기 자신과의 내적", "벡터 길이가 길수록 커짐 (one 은 상대적으로 작음)"], say: "[강의 대본] 대각선은 자기 자신과의 내적, 즉 벡터 길이의 제곱입니다." },
        { hl: [[0, 1], [1, 0], [2, 4], [4, 2]], text: ["S 는 **대칭 행렬**: S[i][j] = S[j][i]", "가중치 없는 어텐션의 한계 — '나는 너를 보는데 너는 나를 덜 본다'를 표현 못 함", "3.4절에서 W_q, W_k 로 이 대칭을 깹니다"], say: "[강의 대본] 대칭이라는 점은 중요한 한계입니다. 학습 가능한 Q, K 가 왜 필요한지의 복선입니다." }] },
    { type: "grid", title: "행별 소프트맥스 후 가중치 행렬 A", lead: "각 행의 합이 1. 행 i 는 '토큰 i 가 누구를 얼마나 보는가'입니다.", data: M.round2(A, 3), rowLabels: lbl, colLabels: lbl, fmt: 3,
      frames: [{ hlRow: 1, text: ["journey 행: 앞에서 손계산한 α₂ 와 같음"] }, { hlCol: 1, text: ["열 방향 합은 1이 아닙니다", "`dim=-1` 로 **행 방향** 소프트맥스를 해야 하는 이유"], say: "[강의 대본] dim 인자를 잘못 주면 열 방향으로 정규화되어 의미가 완전히 달라집니다. 실습에서 가장 자주 나오는 실수입니다." }] },
    { type: "exercise", id: "3-B", title: "점수 행렬의 성질", q: ["가중치 없는 셀프 어텐션의 점수 행렬 S = X·Xᵀ 에 대해 답하세요.", "① S 가 항상 대칭인 이유는?", "② A = softmax(S) 도 대칭인가요? 이유는?", "③ 모든 토큰 벡터에 같은 상수 벡터 c 를 더하면 A 는 바뀔까요?"], hint: ["(XXᵀ)ᵀ = XXᵀ", "소프트맥스는 행마다 다른 분모로 나눔", "직접 작은 예로 계산해 보기"],
      answer: "① (XXᵀ)ᵀ = (Xᵀ)ᵀXᵀ = XXᵀ 이므로 대칭. ② 일반적으로 대칭이 아님: 행마다 분모(행의 exp 합)가 달라 A[i][j]≠A[j][i]. ③ 바뀝니다. x+c 의 내적은 x·y + x·c + c·y + c·c 로, 행 i 안에서 x_i·c 와 c·c 는 상수라 소프트맥스에서 사라지지만 c·y_j 항은 열마다 달라 가중치가 변합니다.", level: "심화" },
  ],
  "S:3": [
    { type: "cards", title: "Q·K·V 는 같은 입력의 세 가지 '역할'", lead: "한 토큰 벡터를 세 개의 행렬로 각각 투영해 세 가지 역할을 맡깁니다.", cards: [
      { h: "쿼리 q = x·W_q", t: ["'나는 무엇을 찾는가'", "현재 토큰의 질문"] }, { h: "키 k = x·W_k", t: ["'나는 어떤 내용을 담고 있나'", "다른 토큰이 검색할 색인"] }, { h: "값 v = x·W_v", t: ["'선택되면 무엇을 넘겨줄까'", "실제로 섞이는 내용"] }],
      notes: "[강의 대본] 도서관 비유: 쿼리는 내 질문, 키는 책 제목 색인, 값은 책 내용. 제목(키)으로 관련도를 정하고 실제로 가져가는 건 내용(값)입니다. 키와 값을 분리한 덕분에 '찾는 기준'과 '가져갈 정보'를 따로 학습할 수 있습니다." },
    { type: "grid", title: "투영 행렬 예시 (d_in=3 → d_out=2)", lead: "손계산을 위해 정한 작은 행렬입니다. 실제로는 무작위로 시작해 훈련으로 학습됩니다.", data: [...Wq.map((r, i) => [...r, "", ...Wk[i], "", ...Wv[i]])], colLabels: ["Wq0", "Wq1", "", "Wk0", "Wk1", "", "Wv0", "Wv1"], rowLabels: ["in 0", "in 1", "in 2"], fmt: 1,
      side: ["세 행렬 모두 3×2", "입력 1개(3차원) → q, k, v 각 2차원", "`nn.Linear(3, 2, bias=False)` 의 weight 는 **2×3** (전치 모양)으로 저장됨"], notes: "[강의 대본] nn.Linear 의 weight 가 전치 모양이라는 점을 지금 짚어 두면 3.4.2 에서 덜 헷갈립니다." },
    { type: "grid", title: "Q, K, V 계산 결과 (6×2 씩)", lead: "Q = X·W_q, K = X·W_k, V = X·W_v", data: X.map((_, i) => [...Q[i].map((v) => M.r(v, 3)), "", ...K[i].map((v) => M.r(v, 3)), "", ...V[i].map((v) => M.r(v, 3))]), rowLabels: lbl, colLabels: ["q0", "q1", "", "k0", "k1", "", "v0", "v1"],
      frames: [{ hlRow: 1, text: [`journey: q = [${Q[1].map((v) => M.r(v, 3)).join(", ")}]`, `= ${X[1].join("·")} 와 W_q 의 행렬 곱`, "직접 한 칸 계산해 확인해 보세요"] }, { text: ["Q 와 K 가 다르므로 점수 행렬은 **더 이상 대칭이 아님**", "V 는 점수 계산에 쓰이지 않고 마지막에만 쓰임"] }],
      notes: "[강의 대본] journey 의 q0 를 칠판에서 같이 계산합니다: 0.55×0.2 + 0.87×0.1 + 0.66×0.5." },
    { type: "grid", title: "스케일된 점수 Q·Kᵀ / √d_k", lead: "d_k = 2 → √2 로 나눔", data: M.round2(Ssc, 3), rowLabels: lbl, colLabels: lbl, fmt: 3,
      frames: [{ text: ["행렬이 비대칭: 토큰 i 가 j 를 보는 정도 ≠ j 가 i 를 보는 정도", "이제 '관계의 방향'을 학습할 수 있음"] }, { hlRow: 1, text: ["journey 행만 따로 보면 3.3절과 다른 순위가 나올 수 있음", "학습된 W_q, W_k 가 '무엇을 관련 있다고 볼지'를 결정"] }],
      notes: "[강의 대본] 3.3절의 점수 행렬과 나란히 놓고 대칭성이 깨졌음을 확인합니다." },
    { type: "deriv", title: "왜 √d_k 로 나누나? 분산으로 따져 보기", lead: "q, k 의 각 원소가 평균 0, 분산 1 인 독립 확률변수라고 가정",
      lines: [
        { eq: "q·k = Σᵢ qᵢ kᵢ   (i = 1 … d_k)", why: "d_k 개 항의 합", say: "[강의 대본] 내적은 항 d_k 개의 합입니다." },
        { eq: "Var(qᵢ kᵢ) = Var(qᵢ)·Var(kᵢ) = 1", why: "독립·평균 0 이면 곱의 분산 = 분산의 곱", say: "[강의 대본] 각 항의 분산은 1입니다." },
        { eq: "Var(q·k) = d_k", why: "독립 항 d_k 개의 합", say: "[강의 대본] 그래서 내적의 분산은 d_k, 표준편차는 √d_k 입니다." },
        { eq: "Var(q·k / √d_k) = 1", why: "√d_k 로 나누면 차원과 무관하게 분산 1", say: "[강의 대본] 차원이 64든 768이든 점수의 퍼짐 정도가 비슷하게 유지됩니다." },
        { eq: "점수가 크면 softmax → 원-핫에 가까움 → 기울기 ≈ 0", why: "그래서 스케일링 없이는 학습이 느려짐", say: "[강의 대본] 실습 3-2 에서 이 현상을 숫자로 확인합니다." }] },
    { type: "table", title: "d_k 에 따른 내적 크기 (시뮬레이션)", lead: "평균 0, 분산 1 인 무작위 벡터 1,000쌍의 내적 표준편차 — 이론값 √d_k 와 비교",
      head: ["d_k", "이론 표준편차 √d_k", "스케일 후 표준편차", "softmax 최댓값 경향"], colW: [1.6, 3.4, 3.4, 3.9],
      rows: (() => { const g = M.rng(7); const nrm = () => { let u = 0, v = 0; while (!u) u = g(); v = g(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }; return [2, 16, 64, 256, 768].map((d) => { const xs = []; for (let t = 0; t < 1000; t++) { let s = 0; for (let i = 0; i < d; i++) s += nrm() * nrm(); xs.push(s); } const sd = Math.sqrt(M.variance(xs)); return [String(d), M.r(Math.sqrt(d), 2).toFixed(2) + ` (측정 ${M.r(sd, 2).toFixed(2)})`, M.r(sd / Math.sqrt(d), 2).toFixed(2), d >= 64 ? "스케일 없으면 거의 1 (원-핫)" : "완만"]; }); })(),
      note: "측정값은 고정 시드 의사난수로 계산한 예시입니다. 실습 3-2에서 직접 확인하세요.",
      notes: "[강의 대본] 표를 보면 차원이 커질수록 내적의 표준편차가 √d_k 만큼 커지고, 나누면 1 근처로 돌아옵니다." },
    { type: "grid", title: "스케일된 가중치와 문맥 벡터", lead: "softmax(QKᵀ/√d_k) · V → 각 토큰의 2차원 문맥 벡터", data: Aw.map((row, i) => [...row.map((v) => M.r(v, 3)), "", ...M.matmul([row], V)[0].map((v) => M.r(v, 3))]), rowLabels: lbl, colLabels: [...lbl, "", "z0", "z1"],
      frames: [{ hlRow: 1, text: ["왼쪽 6칸: 가중치 (행 합 1)", "오른쪽 2칸: 그 가중치로 V 를 섞은 결과"] }], notes: "[강의 대본] 출력 차원은 V 의 차원(d_out=2)과 같습니다. 입력 차원 3과 달라도 된다는 점을 강조합니다." },
    { type: "flow", title: "SelfAttention 한 번의 순전파", nodes: [{ t: "입력 x", sub: "[6, 3]" }, { t: "Q, K, V 투영", sub: "각 [6, 2]" }, { t: "점수 QKᵀ", sub: "[6, 6]" }, { t: "÷√d_k, softmax", sub: "[6, 6] 행 합 1" }, { t: "가중합 A·V", sub: "[6, 2]" }],
      frames: [0, 1, 2, 3, 4].map((i) => ({ hl: i, text: [["토큰 6개, 차원 3", "nn.Linear 세 개가 동시에 적용", "토큰 쌍마다 관련도 하나", "크기 조절 후 확률처럼 정규화", "관련도만큼 값을 섞어 문맥 벡터 완성"][i]], say: `[강의 대본] ${i + 1}단계: 모양 ${["[6,3]", "[6,2]×3", "[6,6]", "[6,6]", "[6,2]"][i]} 를 말로 확인합니다.` })) },
    { type: "exercise", id: "3-C", title: "투영 차원 바꿔 보기", q: ["d_in=3, d_out=4 로 `SelfAttention_v2` 를 만들고 입력 `inputs`(6×3)를 넣었습니다.", "① W_query.weight 의 모양은?", "② 점수 행렬의 모양은?", "③ 출력 문맥 벡터의 모양은?", "④ 학습 파라미터 수는 (bias 없음)?"], hint: ["nn.Linear(in, out).weight 는 [out, in]", "점수 행렬은 토큰 수 × 토큰 수"],
      answer: "① [4, 3] ② [6, 6] (d_out 과 무관) ③ [6, 4] ④ 3개 행렬 × 4×3 = 36개" },
  ],
  "S:4": [
    { type: "grid", title: "코잘 마스크: 대각선 위를 가린다", lead: "토큰 i 는 자기 자신과 앞 토큰(0 … i)만 볼 수 있습니다.", data: Wd.map((_, i) => Wd.map((__, j) => (j > i ? "✕" : "○"))), rowLabels: lbl, colLabels: lbl,
      frames: [0, 2, 5].map((i) => ({ hlRow: i, mask: true, text: [`${Wd[i]} 는 ${Wd.slice(0, i + 1).join(", ")} 만 봄`, i === 0 ? "첫 토큰은 자기 자신만 볼 수 있음" : i === 5 ? "마지막 토큰은 문장 전체를 봄" : "미래 토큰(회색)은 보이지 않음"], say: `[강의 대본] ${Wd[i]} 행: 대각선 위쪽은 회색입니다. 다음 단어를 예측하는 모델이 답을 미리 보면 안 되기 때문입니다.` })) },
    { type: "grid", title: "-inf 마스킹 후 점수", lead: "가릴 자리에 -∞ 를 넣으면 exp(-∞) = 0 이 되어 소프트맥스 후 정확히 0", data: masked.map((row) => row.map((v) => (v === -Infinity ? "-inf" : M.r(v, 3)))), rowLabels: lbl, colLabels: lbl,
      frames: [{ mask: true, text: ["`masked_fill(mask.bool(), -torch.inf)`", "행마다 남은 값만으로 소프트맥스"] }] },
    { type: "grid", title: "마스킹된 가중치 행렬", lead: "행 합은 여전히 1 — 남은 위치끼리만 나눠 가짐", data: M.round2(Am, 3), rowLabels: lbl, colLabels: lbl, fmt: 3,
      frames: [{ mask: true, hlRow: 0, text: ["첫 행은 [1, 0, 0, 0, 0, 0]", "자기 자신만 볼 수 있으니 가중치 전부가 자기에게"] }, { mask: true, hlRow: 2, text: ["3번째 행: 앞 3개끼리 합 1", "소프트맥스 후 0으로 만들고 다시 정규화하는 방법(방법 1)과 결과가 같음"], say: "[강의 대본] 방법 1과 방법 2의 결과가 같음을 숫자로 확인시켜 줍니다." }] },
    { type: "deriv", title: "두 방법이 같은 결과를 내는 이유", lead: "방법 1: softmax 후 0으로 지우고 재정규화 / 방법 2: -inf 마스킹 후 softmax",
      lines: [
        { eq: "방법1: aⱼ = exp(ωⱼ)/Σ_all exp(ω)", why: "전체로 나눈 뒤", say: "[강의 대본] 먼저 전체 합으로 나눈 가중치입니다." },
        { eq: "      aⱼ' = aⱼ / Σ_{k≤i} aₖ", why: "남은 위치 합으로 다시 나눔", say: "[강의 대본] 미래 위치를 지우고 다시 합이 1이 되게 나눕니다." },
        { eq: "      = exp(ωⱼ) / Σ_{k≤i} exp(ωₖ)", why: "공통 분모가 약분됨", say: "[강의 대본] 전체 합 분모가 위아래에서 약분됩니다." },
        { eq: "방법2: exp(-∞)=0 → 같은 식", why: "처음부터 남은 위치만 더함", say: "[강의 대본] 방법 2는 처음부터 이 식을 계산합니다. 계산이 한 번 줄어 효율적입니다." }] },
    { type: "bullets", title: "왜 '정보 누설(leakage)'이 문제인가", bullets: ["훈련 목표: 위치 i 에서 **i+1 번째 토큰**을 맞히기", "마스크가 없으면 위치 i 의 문맥 벡터에 정답 토큰 정보가 섞여 들어감", "그러면 모델은 '베끼기'를 배우고 훈련 손실만 낮아짐", "추론 때는 미래 토큰이 없으므로 성능이 무너짐", "→ 마스크는 훈련과 추론의 조건을 **똑같이** 맞춰 주는 장치"],
      side: { title: "확인 질문", text: ["마스크를 빼고 훈련하면 훈련 손실은 어떻게 될까?", "→ 빠르게 0 근처로 떨어지지만 생성은 엉망"] } },
    { type: "grid", title: "드롭아웃 50% 적용 예", lead: "무작위로 절반을 0으로, 남은 값은 1/(1-p)=2배", data: (() => { const g = M.rng(123); return Am.map((row) => row.map((v) => (v === 0 ? 0 : g() < 0.5 ? 0 : M.r(v * 2, 3)))); })(), rowLabels: lbl, colLabels: lbl, fmt: 3,
      frames: [{ mask: true, text: ["값을 2배로 키워 **기댓값을 유지**", "행 합이 더 이상 1이 아님 — 정상", "훈련 때만 적용, `model.eval()` 이면 꺼짐"], say: "[강의 대본] 드롭아웃 후 행 합이 1이 아니어도 괜찮습니다. 평균적으로는 원래 값과 같습니다." }] },

    { type: "cards", title: "코잘 마스크 대 패딩 마스크", cards: [
      { h: "코잘 마스크", t: ["미래 위치를 가림 (위쪽 삼각형)", "모든 문장에 같은 모양", "다음 토큰 예측의 조건"] },
      { h: "패딩 마스크", t: ["길이를 맞추려 채운 <pad> 위치를 가림", "문장마다 다른 모양", "7장에서는 대신 손실 계산 때 -100 으로 무시"] }],
      notes: "[강의 대본] 둘은 목적이 다릅니다. 이 장의 GPT는 코잘 마스크만 씁니다. 패딩 처리는 7장에서 손실 쪽에서 해결한다는 점을 미리 알려 둡니다." },
    { type: "table", title: "nan 이 나올 때 점검표", head: ["증상", "원인", "해결"], colW: [3.0, 4.6, 4.7],
      rows: [["어텐션 가중치 첫 행이 nan", "diagonal=0 으로 자기 자신까지 가림 → 행 전체 -inf", "`triu(..., diagonal=1)`"], ["점수 전체가 inf", "스케일링 없이 큰 값 → exp 넘침 (float16)", "√d_k 로 나누기, float32 확인"], ["출력이 매번 다름", "드롭아웃이 켜진 상태", "`model.eval()`"], ["배치 결과가 섞임", "`.T` 로 배치 축까지 전치", "`transpose(1, 2)`"]] },
    { type: "bullets", title: "어텐션 맵을 해석할 때 주의할 점", bullets: ["어텐션 가중치가 크다 ≠ 모델이 그 단어 때문에 그렇게 판단했다", "값 벡터 v 의 크기, 이후 층(FFN, 잔차)이 결과를 크게 바꿈", "헤드·층마다 패턴이 달라 하나만 보고 결론 내리면 위험", "시각화는 **가설을 세우는 도구**로만 사용", "실습: 학습된 GPT-2(5장)의 어텐션 맵을 그려 보면 '바로 앞 토큰'을 보는 헤드가 흔함"] },
    { type: "exercise", id: "3-D", title: "마스크 직접 만들기", q: ["context_length=5 일 때 `torch.triu(torch.ones(5, 5), diagonal=1)` 의 결과를 손으로 쓰세요.", "그리고 `diagonal=0` 으로 바꾸면 무엇이 달라지며, 왜 틀린 마스크인가요?"], hint: ["triu = 위쪽 삼각형(upper triangle)", "diagonal=1 은 대각선 바로 위부터"],
      answer: "diagonal=1: 대각선 위쪽만 1 (행 i 에서 j>i 위치). diagonal=0 이면 대각선도 1이 되어 자기 자신까지 가려집니다. 그러면 첫 토큰 행은 전부 -inf 가 되어 softmax 결과가 nan 이 됩니다." },
  ],
  "S:5": [
    { type: "flow", title: "멀티 헤드: 여러 관점을 동시에", lead: "같은 입력을 서로 다른 W_q, W_k, W_v 로 여러 번 어텐션하고 결과를 이어 붙입니다.", nodes: [{ t: "입력 x [b, n, d_in]" }, { t: "헤드 1: 문법 관계?" }, { t: "헤드 2: 지시어 관계?" }, { t: "… 헤드 h" }, { t: "concat [b, n, h·d_head]" }, { t: "out_proj → [b, n, d_out]" }], vertical: true,
      frames: [{ hl: 1, h: "헤드마다 다른 '시선'", text: ["헤드마다 별도 가중치 → 서로 다른 관련성 패턴을 학습", "예: 한 헤드는 바로 앞 단어, 다른 헤드는 주어-동사"] }, { hl: 4, h: "이어 붙이기", text: ["각 헤드 출력 d_head 차원을 나란히 붙임", "d_out = num_heads × head_dim"] }, { hl: 5, h: "출력 투영", text: ["헤드 정보를 섞는 선형층", "GPT-2에서도 그대로 사용"] }] },
    { type: "table", title: "GPT-2 크기별 헤드 구성", head: ["모델", "임베딩 d", "헤드 수", "head_dim", "층 수"], colW: [3.0, 2.3, 2.3, 2.3, 2.4],
      rows: [["124M (small)", "768", "12", "64", "12"], ["355M (medium)", "1024", "16", "64", "24"], ["774M (large)", "1280", "20", "64", "36"], ["1558M (XL)", "1600", "25", "64", "48"]],
      note: "모든 크기에서 head_dim=64 로 고정, 헤드 수와 층 수를 늘려 키웁니다.", notes: "[강의 대본] head_dim 이 64로 같다는 점이 재미있습니다. 모델을 키울 때 헤드를 더 많이 두는 방향을 택했습니다." },
    { type: "shapes", title: "가중치 분할 방식의 모양 변화 추적", lead: "b=2, n=6, d_out=4, num_heads=2 → head_dim=2", flow: [{ op: "x", shape: "[2, 6, 3]" }, { op: "W_query(x)", shape: "[2, 6, 4]" }, { op: ".view", shape: "[2, 6, 2, 2]" }, { op: ".transpose(1,2)", shape: "[2, 2, 6, 2]" }, { op: "q @ kᵀ", shape: "[2, 2, 6, 6]" }, { op: "A @ v → 되돌리기", shape: "[2, 6, 4]" }],
      points: ["view: 마지막 차원 4를 (헤드 2 × 2)로 쪼갬 — 데이터 복사 없음", "transpose 로 헤드 축을 앞으로 → 헤드별 배치 행렬 곱", "마지막에 transpose + contiguous + view 로 다시 합침"] },
    { type: "deriv", title: "파라미터 수 계산: GPT-2 small 의 MHA 한 개", lead: "d_in = d_out = 768, qkv_bias=True",
      lines: [
        { eq: "W_q, W_k, W_v: 3 × (768×768) = 1,769,472", why: "가중치" },
        { eq: "bias q, k, v: 3 × 768 = 2,304", why: "qkv_bias=True" },
        { eq: "out_proj: 768×768 + 768 = 590,592", why: "출력 투영 (bias 포함)" },
        { eq: "합계 = 2,362,368", why: "블록 하나의 어텐션", say: "[강의 대본] 12개 블록이면 어텐션만 약 2,800만 개입니다. 4장에서 피드포워드와 비교합니다." }] },
    { type: "exercise", id: "3-E", title: "헤드 수와 연산량", q: ["d_out=768 을 고정하고 num_heads 를 1, 12, 24 로 바꿀 때", "① head_dim 은? ② 파라미터 수는 변하나요? ③ 점수 행렬(어텐션 맵)의 개수는?"], hint: ["head_dim = d_out / num_heads", "W_q 의 크기는 d_in×d_out 그대로"],
      answer: "① 768, 64, 32 ② 변하지 않음 (W_q, W_k, W_v, out_proj 크기는 d_out 에만 의존) ③ 배치당 1, 12, 24개의 n×n 맵. 헤드가 많을수록 다양한 패턴을 보지만 헤드당 표현 차원은 줄어듭니다." },
  ],


  "E:1": [
    { type: "table", title: "어텐션 발전 타임라인", head: ["연도", "제안", "핵심 아이디어", "이 과목과의 연결"], colW: [1.3, 3.2, 4.4, 3.4],
      rows: [["2014", "Seq2Seq (RNN)", "인코더가 문장을 벡터 하나로 요약", "3.1 병목 문제"], ["2014", "바다나우 어텐션", "디코더가 매 단계 입력 전체를 가중 참조", "3.2 어텐션 아이디어"], ["2017", "트랜스포머", "RNN 없이 셀프 어텐션만으로 시퀀스 처리", "3~4장 전체"], ["2018", "GPT-1, BERT", "디코더만 / 인코더만 쓰는 사전 훈련", "1장, 5장"], ["2019", "GPT-2", "더 큰 모델·데이터, 이 과목의 기준 모델", "5장 가중치 로드"], ["2022~", "FlashAttention 등", "같은 계산을 메모리 효율적으로", "3.6 실무 구현"]] },
    { type: "cards", title: "인코더-디코더 대 디코더 전용", cards: [
      { h: "원래 트랜스포머", t: ["인코더: 입력 전체를 양방향으로 봄", "디코더: 출력 생성 + 인코더 참조(교차 어텐션)", "번역에 적합"] },
      { h: "BERT (인코더 전용)", t: ["마스크 없이 양방향", "빈칸 맞히기 → 분류·추출에 강함"] },
      { h: "GPT (디코더 전용)", t: ["코잘 마스크로 한 방향", "다음 토큰 예측 → 생성에 강함", "이 과목에서 만드는 구조"] }] },
  ],
  "E:2": [
    { type: "bullets", title: "for 문 vs 행렬 곱: 같은 계산, 다른 속도", lead: "셀프 어텐션의 모든 내적은 행렬 곱 한 번으로 끝납니다.", bullets: ["for 문 2중: 토큰 n개면 n² 번 파이썬 반복 → 느림", "`inputs @ inputs.T`: 같은 n² 개 내적을 C/CUDA 커널 한 번으로", "GPU는 행렬 곱에 최적화 → 수천 배 빨라질 수 있음", "앞으로 모든 구현은 **행렬 곱 형태**로 씁니다", "검증 습관: 작은 입력에서 for 문 결과와 `torch.allclose` 로 비교"],
      side: { title: "직접 비교", text: ["n=1,000, d=768 에서", "`%timeit` 으로 두 방식 시간을 재 보세요 (실습 3-1 확장)"] } },
    { type: "table", title: "dim 인자 정리: 어느 방향으로 계산하나", head: ["호출", "입력 모양", "결과", "뜻"], colW: [3.8, 2.2, 2.2, 4.1],
      rows: [["`softmax(S, dim=-1)`", "[6, 6]", "[6, 6]", "각 행의 합이 1 (✔ 어텐션)"], ["`softmax(S, dim=0)`", "[6, 6]", "[6, 6]", "각 열의 합이 1 (✘ 틀림)"], ["`S.sum(dim=-1)`", "[6, 6]", "[6]", "행마다 합 → 검증용"], ["`softmax(S, dim=-1)`", "[2, 6, 6]", "[2, 6, 6]", "배치가 있어도 마지막 축 = 행"]],
      notes: "[강의 대본] dim=-1 은 '마지막 축'이라 배치가 붙어도 그대로 동작합니다. 그래서 숫자 대신 -1 을 쓰는 습관을 들입니다." },
  ],
  "E:3": [
    { type: "cards", title: "nn.Parameter 대 nn.Linear", cards: [
      { h: "SelfAttention_v1", t: ["`nn.Parameter(torch.rand(d_in, d_out))`", "x @ W 를 직접 계산", "균등분포 [0,1) 초기화"] },
      { h: "SelfAttention_v2", t: ["`nn.Linear(d_in, d_out, bias=False)`", "weight 는 [d_out, d_in] 로 저장", "Kaiming 계열 초기화 → 훈련이 안정적"] },
      { h: "같은 결과 만들기", t: ["`sa_v1.W_query = nn.Parameter(sa_v2.W_query.weight.T)`", "전치해서 복사하면 출력이 같아짐 (연습 3.1)"] }],
      notes: "[강의 대본] 두 클래스는 수학적으로 같고 초기화와 저장 모양만 다릅니다. 실무에서는 nn.Linear 를 씁니다." },
    { type: "bullets", title: "가중치 초기화가 왜 중요한가", bullets: ["`torch.rand` 는 모든 값이 양수 → 점수가 모두 같은 부호로 커짐", "점수가 크면 softmax 가 한쪽으로 쏠려 기울기가 작아짐", "`nn.Linear` 기본 초기화는 입력 차원에 맞춰 범위를 줄임 (±1/√d_in 수준)", "4장 GPT 모델은 모든 층을 nn.Linear 로 구성 → 별도 초기화 코드 없이도 시작이 안정적", "초기화를 바꾸는 실험은 실습 3-2와 함께 해 볼 만함"] },
    { type: "exercise", id: "3-H", title: "v1 과 v2 를 같게 만들기", q: ["`SelfAttention_v2` 인스턴스 sa_v2 의 가중치를 `SelfAttention_v1` 인스턴스 sa_v1 에 복사해 두 출력이 같도록 하는 코드를 쓰세요."], hint: ["v1 은 x @ W, v2 는 x @ weight.T", "세 행렬 모두 복사"],
      answer: "sa_v1.W_query = torch.nn.Parameter(sa_v2.W_query.weight.T)\nsa_v1.W_key = torch.nn.Parameter(sa_v2.W_key.weight.T)\nsa_v1.W_value = torch.nn.Parameter(sa_v2.W_value.weight.T)\n이후 sa_v1(inputs) 와 sa_v2(inputs) 를 torch.allclose 로 비교하면 True." },
  ],
  "E:4": [
    { type: "flow", title: "CausalAttention 의 배치 처리 흐름", nodes: [{ t: "batch [2, 6, 3]", sub: "같은 문장 2개" }, { t: "Q, K, V [2, 6, 2]" }, { t: "keys.transpose(1, 2)", sub: "[2, 2, 6]" }, { t: "점수 [2, 6, 6]" }, { t: "mask[:n, :n] 적용", sub: "버퍼에서 잘라 씀" }, { t: "softmax + dropout" }, { t: "출력 [2, 6, 2]" }], vertical: true,
      frames: [{ hl: 2, h: "왜 transpose(1, 2)?", text: ["`.T` 는 모든 축을 뒤집어 배치 축까지 바뀜", "마지막 두 축만 바꿔야 배치별 행렬 곱이 됨"] }, { hl: 4, h: "버퍼로 둔 마스크", text: ["`register_buffer('mask', …)` → `model.to(device)` 때 함께 이동", "context_length 크기로 한 번 만들고 실제 길이만큼 잘라 사용"] }] },
    { type: "bullets", title: "register_buffer 를 쓰는 이유", bullets: ["버퍼 = 학습하지 않지만 모델과 함께 다녀야 하는 텐서", "`model.to('cuda')` 하면 파라미터와 함께 GPU로 이동", "`state_dict()` 에 포함 → 저장·로드 시 함께 보존 (persistent=True 기본)", "그냥 속성(self.mask = …)으로 두면 CPU에 남아 **장치 불일치 오류**", "보너스: `Chapter03/03_understanding-buffers` 노트북에서 직접 비교"], side: { title: "오류 예", text: ["Expected all tensors to be on the same device, but found cuda:0 and cpu"] } },
  ],
  "E:5": [
    { type: "table", title: "어텐션의 계산 비용", lead: "문맥 길이 n, 임베딩 d 일 때 (헤드·배치 생략)", head: ["연산", "계산량", "메모리", "n 이 2배면"], colW: [3.4, 3.0, 3.0, 2.9],
      rows: [["Q, K, V 투영", "O(n·d²)", "O(n·d)", "2배"], ["점수 QKᵀ", "O(n²·d)", "O(n²)", "4배"], ["softmax", "O(n²)", "O(n²)", "4배"], ["A·V", "O(n²·d)", "O(n·d)", "4배"]],
      note: "긴 문맥에서 n² 항이 지배 → FlashAttention 등 효율적 구현이 등장한 이유", notes: "[강의 대본] GPT-2 의 문맥 길이 1,024 에서 점수 행렬은 헤드당 약 100만 칸입니다. 문맥을 늘리면 제곱으로 커집니다." },
    { type: "bullets", title: "실무 구현: scaled_dot_product_attention", lead: "파이토치 2.x 는 이 장의 계산 전체를 함수 하나로 제공합니다.", bullets: ["`F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.1)`", "내부적으로 FlashAttention / 메모리 효율 커널을 자동 선택", "결과는 이 장의 `MultiHeadAttention` 과 수치적으로 같음 (허용 오차 내)", "보너스: `Chapter03/02_bonus_efficient-multihead-attention` 에서 속도 비교", "이 과목은 원리를 위해 직접 구현을 계속 사용"] },
    { type: "bullets", title: "미리 보기: 생성할 때의 KV 캐시", bullets: ["텍스트 생성 시 토큰을 하나씩 추가하며 매번 전체를 다시 계산하면 낭비", "앞 토큰의 K, V 는 변하지 않음 → 저장해 두고 새 토큰의 q 만 계산", "코잘 마스크 덕분에 가능한 최적화 (과거만 보므로)", "이 과목 코드는 단순함을 위해 캐시 없이 구현", "원저자 저장소 ch04 보너스에서 KV 캐시 구현을 볼 수 있음"],
      notes: "[강의 대본] KV 캐시는 실무 추론 서버의 핵심입니다. 코잘 마스크가 왜 이를 가능하게 하는지 연결해 설명합니다." },

    { type: "grid", title: "헤드별 어텐션 맵 비교 (예시 가중치)", lead: "같은 입력이라도 헤드마다 W_q, W_k 가 달라 서로 다른 패턴이 생깁니다.", data: (() => { const Wq2 = [[0.5, -0.2], [-0.3, 0.4], [0.1, 0.6]], Wk2 = [[-0.4, 0.3], [0.5, 0.1], [0.2, -0.5]]; const s2 = M.scale(M.matmul(M.matmul(X, Wq2), M.T(M.matmul(X, Wk2))), 1 / Math.sqrt(2)).map((row, i) => row.map((x, j) => (j > i ? -Infinity : x))); return M.round2(s2.map(M.softmax), 2); })(), rowLabels: lbl, colLabels: lbl, fmt: 2,
      frames: [{ mask: true, text: ["헤드 2 (다른 가중치)의 코잘 어텐션 맵", "앞에서 본 헤드 1 맵과 행마다 순위가 다름", "멀티 헤드는 이런 맵 h 개를 동시에 계산"], say: "[강의 대본] 두 맵을 나란히 보여 주며 같은 문장이라도 헤드마다 다른 관계를 본다는 점을 강조합니다." }] },
    { type: "table", title: "두 가지 구현 방식 비교", head: ["", "래퍼 방식 (3.6.1)", "가중치 분할 방식 (3.6.2)"], colW: [2.4, 5.0, 4.9],
      rows: [["구조", "`CausalAttention` 을 h 개 리스트로 보관", "큰 W_q 하나를 헤드 수로 쪼갬"], ["계산", "헤드마다 순서대로 (for 문)", "배치 행렬 곱 한 번"], ["속도", "느림", "빠름 (GPU 친화적)"], ["출력 투영", "없음 (concat 만)", "`out_proj` 로 헤드 정보 혼합"], ["GPT-2 가중치 호환", "어려움", "그대로 로드 가능 (5장)"]] },

    { type: "exercise", id: "3-K", title: "소프트맥스 '날카로움' 조절", q: ["점수 [2.0, 1.0, 0.1] 에 대해 softmax(z/τ) 를 τ = 0.5, 1, 2 에서 계산하고 경향을 설명하세요.", "이 아이디어는 5장 어디에서 다시 나오나요?"], hint: ["τ 가 작을수록 차이가 커짐"],
      answer: `τ=0.5: ${M.fmt(M.softmax([4, 2, 0.2]), 3)}, τ=1: ${M.fmt(M.softmax([2, 1, 0.1]), 3)}, τ=2: ${M.fmt(M.softmax([1, 0.5, 0.05]), 3)}. τ 가 작으면 가장 큰 값에 몰리고(날카로움), 크면 고르게 퍼집니다. 5.3.1 온도 스케일링과 같은 원리이며, √d_k 스케일링도 τ=√d_k 인 셈입니다.` },
    { type: "exercise", id: "3-L", title: "드롭아웃 위치", q: ["드롭아웃을 ① 어텐션 가중치에 적용할 때와 ② 문맥 벡터(출력)에 적용할 때 무엇이 다른가요? 이 장의 클래스는 어느 쪽인가요?"], hint: ["가중치 드롭아웃은 '어떤 토큰을 볼지'를 무작위로 끔"],
      answer: "① 가중치 드롭아웃: 특정 토큰과의 연결을 무작위로 끊어 특정 관계에 과의존하지 않게 함. ② 출력 드롭아웃: 문맥 벡터의 일부 차원을 0으로. 이 장의 CausalAttention/MultiHeadAttention 은 ①(attn_weights 에 dropout). 4장 GPT 블록은 추가로 잔차 직전에 ② 형태의 drop_shortcut 을 둡니다." },
    { type: "exercise", id: "3-I", title: "MHA 출력 모양 예측", q: ["`MultiHeadAttention(d_in=768, d_out=768, context_length=1024, dropout=0.0, num_heads=12)` 에 [8, 100, 768] 입력을 넣을 때", "① keys.view 후 모양 ② transpose 후 ③ 점수 행렬 ④ 최종 출력"], hint: ["head_dim = 768/12"],
      answer: "① [8, 100, 12, 64] ② [8, 12, 100, 64] ③ [8, 12, 100, 100] ④ [8, 100, 768]" },
    { type: "exercise", id: "3-J", title: "헤드 수가 나누어떨어지지 않으면?", q: ["d_out=10, num_heads=3 으로 MultiHeadAttention 을 만들면 어떻게 되나요? 코드의 어느 줄이 이를 막나요?"], hint: ["클래스 생성자의 assert"],
      answer: "assert d_out % num_heads == 0 에서 AssertionError 가 납니다. 10을 3으로 나눌 수 없어 head_dim 이 정수가 되지 않기 때문입니다." },
  ],
  end: [
    { type: "table", title: "이 장의 네 가지 어텐션 한눈에 비교", head: ["단계", "학습 파라미터", "미래 차단", "출력", "클래스"], colW: [3.0, 2.6, 1.8, 2.4, 2.5],
      rows: [["단순 셀프 어텐션", "없음", "×", "[n, d_in]", "—"], ["학습 가능한 셀프 어텐션", "W_q, W_k, W_v", "×", "[n, d_out]", "`SelfAttention_v2`"], ["코잘 어텐션", "W_q, W_k, W_v", "○ + 드롭아웃", "[b, n, d_out]", "`CausalAttention`"], ["멀티 헤드 어텐션", "+ out_proj", "○", "[b, n, d_out]", "`MultiHeadAttention`"]],
      notes: "[강의 대본] 장 정리 표입니다. 각 단계가 이전 단계에 무엇을 더했는지 한 문장씩 말하게 합니다." },
    { type: "exercise", id: "3-F", title: "종합: 손으로 코잘 어텐션 한 행", q: ["토큰 3개, 스케일된 점수 행렬의 3번째 행이 [1.0, 2.0, 0.0] 이고 V = [[1,0],[0,1],[1,1]] 입니다.", "코잘 마스크 후(3번째 행은 모두 보임) 가중치와 문맥 벡터를 구하세요.", "같은 행이 2번째 행이었다면(3번째 위치를 가림) 결과는?"], hint: ["exp(1)=2.718, exp(2)=7.389, exp(0)=1"],
      answer: (() => { const a = M.softmax([1, 2, 0]); const z = [a[0] + a[2], a[1] + a[2]]; const b = M.softmax([1, 2]); return `3번째 행: α = ${M.fmt(a, 4)}, z = ${M.fmt(z, 4)}. 2번째 행이라면 [1,2] 만 사용: α = ${M.fmt(b, 4)}, 0 → z = [${M.r(b[0], 4)}, ${M.r(b[1], 4)}].`; })(), level: "종합" },
    { type: "exercise", id: "3-G", title: "종합: 버그 찾기", q: ["다음 코드의 문제 두 가지를 찾으세요."], code: "attn_scores = queries @ keys.T\nattn_scores.masked_fill(mask.bool(), -torch.inf)\nattn_weights = torch.softmax(attn_scores / keys.shape[-1], dim=0)\ncontext = attn_weights @ values", hint: ["in-place 메서드 이름 끝의 _", "스케일과 dim"],
      answer: "① masked_fill 은 새 텐서를 반환하므로 결과를 버림 → masked_fill_ 사용 또는 대입. ② √d_k 가 아니라 d_k 로 나눔(keys.shape[-1]**0.5 여야 함), dim=0 이 아니라 dim=-1 (행 방향). 배치 입력이면 keys.T 대신 keys.transpose(1, 2) 도 필요." },
  ],
};
