// 부록 D 확장: 훈련 루프 개선 — 개념 해설, 손계산, 단계 그림, 연습문제 (강의용으로 새로 작성)
const M = require("./_math");
const peak = 0.01, init = 0.0001, minlr = 0.1 * init, total = 135, warm = 27;
const lrAt = (st) => (st < warm ? init + st * ((peak - init) / warm) : minlr + (peak - minlr) * 0.5 * (1 + Math.cos(Math.PI * ((st - warm) / (total - warm)))));
const pts = [0, 5, 10, 20, 27, 40, 60, 80, 100, 120, 134];
const g = [3.0, 4.0]; const gn = Math.hypot(...g);

module.exports = {
  start: [
    { type: "cards", title: "부록 D 가 해결하는 문제", cards: [
      { h: "초반 불안정", t: ["무작위 가중치에 큰 학습률 → 손실 폭주", "해결: 학습률 웜업"] },
      { h: "후반 진동", t: ["최적점 근처에서 큰 보폭 → 왔다 갔다", "해결: 코사인 감쇠"] },
      { h: "가끔 튀는 기울기", t: ["특정 배치에서 기울기 폭발", "해결: 그레이디언트 클리핑"] }] },
    { type: "table", title: "5장 train_model_simple 과 비교", head: ["항목", "5장", "부록 D train_model"], colW: [3, 4.4, 4.9],
      rows: [["학습률", "고정 0.0004", "웜업 → 코사인 감쇠"], ["기울기", "그대로", "노름 1.0 으로 클리핑"], ["기록", "손실", "손실 + 학습률"], ["코드 크기", "짧음", "몇 줄 추가"]] },
  ],
  "S:1": [
    { type: "formula", title: "웜업과 코사인 감쇠 식", eqs: [{ eq: "웜업: lr(t) = lr₀ + t·(lr_peak − lr₀)/T_w", note: "t < T_w 동안 선형 증가" }, { eq: "감쇠: lr(t) = lr_min + (lr_peak − lr_min)·½(1 + cos(π·p))", note: "p = (t − T_w)/(T − T_w), 0→1" }],
      vars: [["lr₀", `초기 학습률 ${init}`], ["lr_peak", `최고 학습률 ${peak}`], ["lr_min", `최소 학습률 ${minlr}`], ["T_w", `웜업 스텝 ${warm} (전체의 20%)`], ["T", `전체 스텝 ${total}`]] },
    { type: "table", title: "스텝별 학습률 계산표", head: ["스텝", "구간", "학습률"], colW: [3, 4, 5.3],
      rows: pts.map((t) => [String(t), t < warm ? "웜업" : "코사인 감쇠", lrAt(t).toExponential(3)]), note: "슬라이드 D.2 그래프와 같은 값입니다. 코드로 track_lrs[t] 를 출력해 비교하세요." },
    { type: "deriv", title: "웜업 한 스텝 손계산", lines: [
      { eq: `증가량 = (${peak} − ${init}) / ${warm} = ${M.r((peak - init) / warm, 6)}`, why: "스텝마다 더하는 값" },
      { eq: `t=1: ${init} + 1×증가량 = ${M.r(lrAt(1), 6)}`, why: "" },
      { eq: `t=10: ${M.r(lrAt(10), 6)}`, why: "" },
      { eq: `t=26: ${M.r(lrAt(26), 6)} ≈ peak`, why: "웜업 마지막" }] },
    { type: "deriv", title: "코사인 감쇠 손계산", lines: [27, 54, 81, 108, 134].map((t) => { const p = (t - warm) / (total - warm); return { eq: `t=${t}: p=${M.r(p, 3)}, cos(πp)=${M.r(Math.cos(Math.PI * p), 3)} → lr=${lrAt(t).toExponential(3)}`, why: p < 0.01 ? "최고점" : p > 0.99 ? "거의 최소" : "" }; }) },

    { type: "grid", title: "웜업 길이에 따른 학습률 비교 (스텝 10 시점)", data: [5, 10, 27, 50].map((w) => { const f = (st) => (st < w ? init + st * ((peak - init) / w) : minlr + (peak - minlr) * 0.5 * (1 + Math.cos(Math.PI * ((st - w) / (total - w))))); return [w, f(5).toExponential(2), f(10).toExponential(2), f(60).toExponential(2)]; }), colLabels: ["웜업 스텝", "lr@5", "lr@10", "lr@60"], wide: true, fs: 14,
      frames: [{ hlRow: 0, text: ["웜업이 짧으면 빨리 최고점 → 초반 위험"] }, { hlRow: 3, text: ["웜업이 길면 최고점이 늦고 감쇠 구간이 짧음", "보통 전체의 1~20% 사이에서 실험"] }] },
    { type: "bullets", title: "lr_min 을 0 이 아닌 값으로 두는 이유", bullets: ["0 까지 내리면 마지막 구간은 사실상 학습이 멈춤", "작은 값을 남겨 끝까지 조금씩 개선", "흔한 설정: peak 의 10%", "이 부록은 initial_lr 의 10% (1e-5)", "미세 튜닝 단계로 이어질 때 너무 낮은 lr 은 적응이 느림"] },
    { type: "exercise", id: "D-A", title: "웜업 길이 바꾸기", q: ["전체 스텝 1,000, 웜업 10% 일 때 웜업 스텝 수는? lr_peak=6e-4, lr₀=0 이면 100번째 스텝의 학습률과 550번째 스텝(감쇠 중간)의 학습률은? (lr_min=6e-5)"], hint: ["감쇠 구간 p = (550−100)/900 = 0.5"],
      answer: `웜업 100 스텝. t=100: 6e-4 (최고점). t=550: p=0.5, cos(π/2)=0 → lr = 6e-5 + (6e-4−6e-5)×0.5 = ${(6e-5 + (6e-4 - 6e-5) * 0.5).toExponential(2)}` },
  ],
  "S:2": [
    { type: "deriv", title: "그레이디언트 클리핑 손계산", lead: `기울기 벡터 g = [${g.join(", ")}], max_norm = 1.0`,
      lines: [
        { eq: `‖g‖₂ = √(${g[0]}² + ${g[1]}²) = ${gn}`, why: "L2 노름" },
        { eq: `${gn} > 1.0 → 클리핑`, why: "한계 초과" },
        { eq: `배율 = 1.0 / ${gn} = ${M.r(1 / gn, 2)}`, why: "" },
        { eq: `g' = [${M.r(g[0] / gn, 2)}, ${M.r(g[1] / gn, 2)}], ‖g'‖ = 1`, why: "방향 유지, 크기만 줄임" }] },
    { type: "bullets", title: "클리핑이 방향을 유지하는 이유", bullets: ["모든 파라미터의 기울기에 **같은 배율**을 곱함", "그래서 업데이트 방향은 그대로, 크기만 제한", "값 하나하나를 자르는 clip_grad_value_ 와 다름 (방향이 바뀔 수 있음)", "노름이 max_norm 보다 작으면 아무것도 안 함", "LLM 훈련에서 1.0 이 흔한 기본값"] },
    { type: "flow", title: "훈련 스텝 안에서 클리핑 위치", nodes: [{ t: "zero_grad" }, { t: "loss.backward()" }, { t: "clip_grad_norm_(params, 1.0)" }, { t: "optimizer.step()" }],
      frames: [{ hl: 2, text: ["backward 로 기울기가 계산된 **뒤**, step **전**에", "순서가 바뀌면 효과 없음"] }] },

    { type: "table", title: "clip_grad_norm_ 과 clip_grad_value_", head: ["", "clip_grad_norm_", "clip_grad_value_"], colW: [2.6, 4.8, 4.9],
      rows: [["기준", "전체 기울기 벡터의 길이", "원소 하나하나의 값"], ["방향", "유지", "바뀔 수 있음"], ["예 g=[3, 0.5], 한계 1", "[0.986, 0.164] (길이 1)", "[1.0, 0.5]"], ["LLM 에서", "표준", "드묾"]] },
    { type: "exercise", id: "D-B", title: "노름 계산", q: ["파라미터 두 개의 기울기가 각각 [1, 2] 와 [2] 입니다. 전체 L2 노름과 max_norm=1.5 로 클리핑한 결과는?"], hint: ["모든 기울기를 하나로 이어 붙여 노름 계산"],
      answer: `전체 노름 = √(1+4+4) = 3. 배율 0.5 → [0.5, 1.0] 과 [1.0]` },
  ],
  "S:3": [
    { type: "flow", title: "train_model 한 스텝 전체", vertical: true, nodes: [{ t: "global_step += 1" }, { t: "웜업 또는 코사인으로 lr 계산" }, { t: "param_group['lr'] = lr 로 적용" }, { t: "loss 계산 → backward" }, { t: "웜업이 끝났으면 clip_grad_norm_" }, { t: "optimizer.step()" }],
      frames: [{ hl: 2, h: "학습률 적용", text: ["옵티마이저 생성 시 lr 보다 매 스텝 설정한 값이 우선"] }, { hl: 4, h: "클리핑 조건", text: ["원 코드는 웜업 이후에만 클리핑", "웜업 중에는 학습률이 작아 폭발 위험이 낮음"] }] },
    { type: "table", title: "부록 D 결과 해석 (경향)", head: ["항목", "5장 방식", "부록 D 방식"], colW: [3, 4.6, 4.7],
      rows: [["초반 손실", "빠르게 감소", "웜업 동안 천천히, 이후 안정적"], ["최종 훈련 손실", "낮음", "비슷하거나 낮음"], ["검증 손실", "과적합", "여전히 과적합 (데이터가 작음)"], ["안정성", "가끔 튐", "덜 튐"]], note: "작은 데이터에서는 차이가 크지 않을 수 있습니다. 큰 모델·데이터에서 효과가 뚜렷합니다." },
    { type: "exercise", id: "D-C", title: "스케줄러 클래스로 바꾸기", q: ["부록 D 의 수동 학습률 계산을 `torch.optim.lr_scheduler.LambdaLR` 로 바꾸는 lambda 함수를 작성하세요 (lr 배율을 반환)."], hint: ["base lr = peak, 배율 = lrAt(step)/peak"],
      answer: "lr_lambda = lambda s: (init + s*(peak-init)/warm)/peak if s < warm else (minlr + (peak-minlr)*0.5*(1+math.cos(math.pi*(s-warm)/(total-warm))))/peak; scheduler = LambdaLR(optimizer, lr_lambda); 매 스텝 optimizer.step() 후 scheduler.step(). (실습 정답 검증에서 동등성 확인)" },
  ],

  "E:1": [
    { type: "grid", title: "학습률 곡선을 숫자로 그려 보기", lead: "전체 135 스텝을 15 스텝 간격으로 (×1e-3)", data: [Array.from({ length: 10 }, (_, k) => k * 15), Array.from({ length: 10 }, (_, k) => M.r(lrAt(k * 15) * 1000, 2))], rowLabels: ["스텝", "lr ×1e-3"],
      frames: [{ hl: [[1, 0], [1, 1]], text: ["0~27 스텝: 선형 증가"] }, { hl: [[1, 2]], text: ["30 스텝 근처: 최고점 근처"] }, { hl: [[1, 8], [1, 9]], text: ["끝으로 갈수록 0 근처까지 부드럽게 감소"] }] },
    { type: "table", title: "다른 학습률 스케줄 비교", head: ["스케줄", "모양", "특징"], colW: [3, 4, 5.3],
      rows: [["고정", "평평", "단순, 후반 진동"], ["계단(Step)", "일정 간격으로 1/10", "고전 CNN 훈련"], ["선형 감쇠", "직선으로 0까지", "BERT 계열 미세 튜닝"], ["웜업 + 코사인", "올라갔다 곡선으로 하강", "GPT 계열 사전 훈련 (이 부록)"], ["One-cycle", "올라갔다 내려감 + 모멘텀 조절", "빠른 수렴 실험"]] },
    { type: "deriv", title: "왜 웜업이 필요한가 (Adam 관점)", lines: [
      { eq: "초기에는 v(기울기 제곱 평균) 추정이 불안정", why: "데이터를 아직 적게 봄" },
      { eq: "업데이트 ≈ lr · m / √v", why: "v 가 작게 추정되면 보폭이 과도" },
      { eq: "큰 lr × 과도한 보폭 → 손실 폭주", why: "초반 발산" },
      { eq: "작은 lr 로 시작해 v 가 안정되면 키움", why: "웜업의 역할" }] },
    { type: "exercise", id: "D-E", title: "스케줄 그래프 그리기", q: ["lrAt 함수를 파이썬으로 옮겨 total=1000, warmup=100, peak=6e-4 로 그래프를 그리고, 웜업을 0, 50, 200 으로 바꾼 곡선을 겹쳐 그리세요."], hint: ["matplotlib plot 4개"],
      answer: "평가: 웜업이 길수록 최고점 도달이 늦고 감쇠 구간이 짧아지는 형태를 정확히 그렸는지." },
    { type: "bullets", title: "학습률 찾기(LR range test) 아이디어", bullets: ["아주 작은 lr 에서 시작해 스텝마다 지수적으로 키우며 손실 기록", "손실이 가장 빠르게 줄어드는 구간의 lr 을 후보로", "손실이 폭발하기 직전 lr 의 1/10 정도를 peak 로 정하는 경험칙", "짧은 실험으로 하이퍼파라미터 탐색 시간을 줄임", "과제: 부록 D 훈련 코드로 직접 해 보기"] },

    { type: "grid", title: "선형 감쇠와 코사인 감쇠 비교 (웜업 이후, ×1e-3)", data: [0, 0.2, 0.4, 0.6, 0.8, 1.0].map((p) => [p, M.r((peak - (peak - minlr) * p) * 1000, 2), M.r((minlr + (peak - minlr) * 0.5 * (1 + Math.cos(Math.PI * p))) * 1000, 2)]), colLabels: ["진행률 p", "선형", "코사인"], fmt: 2,
      frames: [{ hlRow: 1, text: ["초반: 코사인이 더 오래 높은 학습률 유지"] }, { hlRow: 4, text: ["후반: 코사인이 더 빨리 낮아져 부드럽게 수렴"] }] },
    { type: "exercise", id: "D-I", title: "선형 감쇠 구현", q: ["부록 D 코드의 코사인 식을 선형 감쇠(lr = peak − (peak − min)·p)로 바꾸고, 두 스케줄의 손실 곡선을 비교하세요."], hint: ["progress 계산은 그대로"],
      answer: "lr = peak_lr - (peak_lr - min_lr) * progress. 작은 데이터에서는 두 곡선 차이가 작음. 평가: 학습률 그래프와 손실 곡선을 함께 제시." },

    { type: "grid", wide: true, title: "학습률 너무 크면/작으면 손실 곡선은?", data: [["너무 큼", "초반 급등, nan, 진동", "웜업, peak 낮추기"], ["적당", "꾸준히 감소 후 완만", "—"], ["너무 작음", "아주 천천히 감소", "peak 높이기, 더 오래 훈련"], ["감쇠 없음", "후반 진동, 정체", "코사인 감쇠"]], colLabels: ["학습률", "손실 곡선 모양", "처방"], fs: 14,
      frames: [{ hlRow: 0, text: ["부록 D 의 peak 0.01 은 일부러 큰 값 → 웜업 효과가 잘 보임"] }, { hlRow: 3, text: ["감쇠는 마지막 정밀 조정 단계"] }] },

    { type: "flow", title: "부록 D 핵심 정리", nodes: [{ t: "웜업" }, { t: "코사인 감쇠" }, { t: "클리핑" }, { t: "기록·비교" }],
      frames: [0, 1, 2, 3].map((i) => ({ hl: i, text: [["초반 큰 보폭으로 망가지는 것 방지"], ["후반 작은 보폭으로 정밀 조정"], ["가끔 튀는 기울기의 크기 제한, 방향 유지"], ["학습률·손실·노름을 함께 보고 한 번에 하나씩 바꾸기"]][i] })) },
    { type: "exercise", id: "D-N", title: "개념 확인 퀴즈", q: ["① 웜업 중 학습률은 어떻게 변하나? ② 코사인 감쇠의 끝값은? ③ clip_grad_norm_ 은 기울기의 무엇을 바꾸고 무엇을 유지하나? ④ 클리핑은 backward 와 step 사이 어디에?"], hint: ["부록 D 정리 슬라이드"],
      answer: "① 초기값에서 최고점까지 선형 증가 ② min_lr ③ 크기를 줄이고 방향은 유지 ④ backward 뒤, step 앞" },
  ],
  "E:2": [
    { type: "deriv", title: "기울기 폭발이 생기는 이유", lead: "깊은 신경망에서 층마다 기울기에 비슷한 값이 곱해진다고 가정",
      lines: [
        { eq: "배율 1.1 × 48층 = 1.1⁴⁸ ≈ " + M.r(Math.pow(1.1, 48), 1), why: "조금만 커도 폭발" },
        { eq: "배율 0.9 × 48층 = 0.9⁴⁸ ≈ " + M.r(Math.pow(0.9, 48), 4), why: "조금만 작아도 소실" },
        { eq: "잔차 + LayerNorm 으로 대부분 완화", why: "4장 구조" },
        { eq: "그래도 특정 배치에서 튀는 경우 → 클리핑", why: "안전장치" }] },
    { type: "grid", title: "클리핑 전후 기울기 노름 (예시 기록)", data: [[1, 0.8, 0.8], [2, 1.4, 1.0], [3, 0.6, 0.6], [4, 7.2, 1.0], [5, 0.9, 0.9], [6, 2.3, 1.0]], colLabels: ["스텝", "클리핑 전", "클리핑 후"], fmt: 1,
      frames: [{ hlRow: 3, text: ["스텝 4 의 큰 기울기 7.2 가 1.0 으로 제한", "그 스텝의 업데이트 크기가 1/7 로 줄어 폭주 방지", "값은 설명용 예시"] }] },
    { type: "bullets", title: "기울기 노름 모니터링", bullets: ["`clip_grad_norm_` 은 클리핑 **전** 전체 노름을 반환 → 기록해 두기", "노름이 갑자기 커지는 스텝 = 문제 배치 또는 학습률 과다 신호", "노름이 계속 매우 작으면 학습이 멈춘 것 (소실, 학습률 과소)", "훈련 로그에 손실·학습률·노름을 함께 남기는 습관", "실습: train_model 에 노름 기록 추가 후 그래프"] },
    { type: "exercise", id: "D-F", title: "노름 기록 추가", q: ["train_model 에서 clip_grad_norm_ 의 반환값을 리스트에 저장해 스텝별 그래프를 그리는 코드를 추가하세요."], hint: ["norm = torch.nn.utils.clip_grad_norm_(...)"],
      answer: "norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0); track_norms.append(norm.item()). 웜업 중에도 기록하려면 클리핑 조건과 별도로 노름을 계산(max_norm=inf)." },

    { type: "deriv", title: "클리핑 후 업데이트 크기 비교 (스칼라 예)", lead: "기울기 노름 10, max_norm 1, 학습률 0.01 (SGD 가정)",
      lines: [
        { eq: "클리핑 없음: 이동 거리 = 0.01 × 10 = 0.1", why: "큰 한 걸음" },
        { eq: "클리핑: 기울기 노름 1 로 축소", why: "배율 0.1" },
        { eq: "이동 거리 = 0.01 × 1 = 0.01", why: "1/10" },
        { eq: "Adam 은 원래 보폭이 표준화되지만 큰 기울기가 m, v 를 흔듦", why: "그래서 Adam 에서도 클리핑이 도움" }] },
    { type: "exercise", id: "D-J", title: "max_norm 바꿔 보기", q: ["max_norm 을 0.1, 1.0, 10.0 으로 바꿔 부록 D 훈련을 실행하고 최종 훈련·검증 손실을 비교하세요. 0.1 이면 어떤 일이 예상되나요?"], hint: ["너무 작은 한계"],
      answer: "0.1 이면 거의 모든 스텝이 강하게 잘려 학습이 느려짐(사실상 학습률 감소). 10.0 이면 클리핑이 거의 작동하지 않음. 1.0 이 균형점인 경우가 많음." },

    { type: "grid", wide: true, title: "D.3 클리핑 예제 출력 읽기", data: [["find_highest_gradient(model) — 클리핑 전", "가장 큰 기울기 원소 (예: 0.04 수준)"], ["clip_grad_norm_(…, max_norm=1.0)", "전체 노름을 1 로 제한"], ["find_highest_gradient(model) — 클리핑 후", "더 작아진 값 (예: 0.02 수준)"]], colLabels: ["단계", "의미"], fs: 13,
      frames: [{ text: ["전체 노름이 1 보다 컸기 때문에 모든 원소가 같은 비율로 줄어듦", "정확한 값은 시드·버전에 따라 다름 — 슬라이드 D.3 출력과 비교"] }] },

    { type: "flow", title: "기울기 폭발을 직접 관찰하는 실험", nodes: [{ t: "peak_lr 을 0.1 로 크게" }, { t: "웜업·클리핑 끔" }, { t: "몇 스텝 훈련" }, { t: "손실·노름 기록" }, { t: "클리핑 켜고 반복" }],
      frames: [{ hl: 3, text: ["손실이 nan 이 되거나 크게 튀는지 확인"] }, { hl: 4, text: ["같은 설정에서 클리핑이 폭주를 막는지 비교", "실습용으로만 — 큰 학습률은 일부러 고른 값"] }] },
  ],
  "E:3": [
    { type: "deriv", title: "그레이디언트 누적: 큰 배치 흉내 내기", lead: "GPU 메모리가 배치 2 만 허용하는데 배치 8 효과를 원할 때",
      lines: [
        { eq: "accum_steps = 8 / 2 = 4", why: "작은 배치 4번" },
        { eq: "loss = loss / accum_steps; loss.backward()", why: "기울기를 평균이 되도록 누적" },
        { eq: "4번마다 optimizer.step(); zero_grad()", why: "그때만 업데이트" },
        { eq: "결과: 배치 8 과 거의 같은 기울기", why: "드롭아웃 등 무작위성 차이만" }] },
    { type: "table", title: "배치 크기와 학습률의 관계 (경험칙)", head: ["배치 크기", "학습률 조정", "비고"], colW: [3, 4, 5.3],
      rows: [["2배", "약 √2 ~ 2배", "기울기 잡음 감소"], ["매우 큼", "웜업을 길게", "초반 안정성"], ["작음", "학습률 낮게", "잡음이 커서"]], note: "절대 규칙이 아닌 출발점입니다. 실험으로 확인하세요." },
    { type: "bullets", title: "훈련 체크포인트 전략", bullets: ["일정 스텝마다 model + optimizer + 스케줄 상태(global_step) 저장", "검증 손실이 최저일 때 별도 'best' 저장", "학습률 스케줄은 global_step 으로 이어서 계산 가능", "디스크 공간을 위해 최근 N 개만 유지", "Colab 세션 끊김 대비 필수"] },

    { type: "table", title: "손실 급등(loss spike) 진단표", head: ["증상", "가능한 원인", "대응"], colW: [3.4, 4.4, 4.5],
      rows: [["특정 스텝에서 손실이 갑자기 튐", "이상한 배치, 큰 기울기", "클리핑, 데이터 확인"], ["초반부터 nan", "학습률 과다, 초기화 문제", "웜업, lr 낮춤"], ["감쇠 후반 정체", "lr_min 너무 낮음", "lr_min 상향"], ["검증만 상승", "과적합", "조기 종료, 정규화"]] },
    { type: "deriv", title: "AdamW 의 가중치 감쇠 한 스텝", lead: "w = 1.0, lr = 0.01, weight_decay = 0.1",
      lines: [
        { eq: "감쇠 항: w ← w − lr·λ·w", why: "기울기와 별개로 적용" },
        { eq: "= 1.0 − 0.01 × 0.1 × 1.0 = 0.999", why: "0.1% 줄어듦" },
        { eq: "이후 Adam 업데이트 추가", why: "기울기 기반 이동" },
        { eq: "1,000 스텝이면 감쇠만으로 ≈ 0.999¹⁰⁰⁰ ≈ " + M.r(Math.pow(0.999, 1000), 3), why: "기울기가 지지하지 않는 가중치는 줄어듦" }] },
    { type: "bullets", title: "실험 기록 습관", bullets: ["설정(lr, 웜업, 배치, 시드)과 결과(최저 검증 손실, 시간)를 표로", "그래프는 손실·학습률·기울기 노름 세 가지", "한 번에 한 가지만 바꾸기", "실험 이름에 날짜·핵심 설정 포함", "도구: CSV + matplotlib 로 충분, 필요하면 TensorBoard·W&B"] },
    { type: "exercise", id: "D-H", title: "하이퍼파라미터 탐색 계획", q: ["peak_lr ∈ {1e-3, 5e-3, 1e-2}, warmup ∈ {10%, 20%} 를 모두 시험하려면 몇 번 훈련해야 하나요? 시간을 줄이는 방법은?"], hint: ["격자 탐색"],
      answer: "3 × 2 = 6번. 줄이는 방법: 에포크를 줄인 짧은 실행으로 후보를 거른 뒤 상위 1~2개만 끝까지, 또는 무작위 탐색, LR range test 로 lr 후보 축소." },
    { type: "exercise", id: "D-G", title: "이어서 훈련할 때의 학습률", q: ["70 스텝에서 저장 후 다시 시작할 때 global_step 을 0 으로 두면 어떤 문제가 생기나요?"], hint: ["웜업이 다시 시작됨"],
      answer: "학습률이 다시 웜업부터 시작해 이미 감쇠 중이던 학습률보다 크게 올라갑니다. 훈련이 흔들릴 수 있으므로 global_step 을 함께 저장해 이어서 계산해야 합니다." },

    { type: "flow", title: "조기 종료(early stopping) 흐름", nodes: [{ t: "에포크마다 검증 손실" }, { t: "최저값 갱신?" }, { t: "예: 모델 저장, 인내 카운터 0" }, { t: "아니오: 카운터 +1" }, { t: "카운터 = patience → 종료" }],
      frames: [{ hl: 2, text: ["best.pth 에 최고 모델 보관"] }, { hl: 4, text: ["patience=3: 3번 연속 개선 없으면 멈춤", "5장 실습 5-3 과 같은 아이디어"] }] },
    { type: "deriv", title: "가중치 지수 이동 평균(EMA) 개념", lead: "θ_ema ← β·θ_ema + (1−β)·θ  (β = 0.999)",
      lines: [
        { eq: "매 스텝 현재 가중치를 조금씩 섞음", why: "최근 가중치의 부드러운 평균" },
        { eq: "평가·배포는 θ_ema 로", why: "훈련 잡음이 줄어든 가중치" },
        { eq: "메모리: 가중치 사본 하나 추가", why: "124M → +0.5 GB" },
        { eq: "대형 모델 훈련에서 자주 쓰는 보조 기법", why: "이 과목 코드에는 없음 (과제)" }] },
    { type: "exercise", id: "D-K", title: "EMA 구현 과제", level: "과제", q: ["부록 D 의 train_model 에 EMA 모델(copy.deepcopy)을 추가해 매 스텝 β=0.99 로 갱신하고, 에포크마다 원래 모델과 EMA 모델의 검증 손실을 비교하세요."], hint: ["for p_ema, p in zip(ema.parameters(), model.parameters()): p_ema.data.mul_(β).add_(p.data, alpha=1-β)"],
      answer: "평가: EMA 갱신 코드 정확성(no_grad), 검증 손실 비교 그래프. 작은 데이터에서는 EMA 검증 손실이 조금 더 안정적인 경향." },

    { type: "table", title: "부록 D 기법 효과 기록 양식", head: ["설정", "최저 검증 손실", "최종 훈련 손실", "손실 급등 횟수", "메모"], colW: [3.4, 2.4, 2.4, 2.3, 1.8],
      rows: [["5장 기본", "", "", "", ""], ["+ 웜업", "", "", "", ""], ["+ 코사인", "", "", "", ""], ["+ 클리핑", "", "", "", ""], ["+ EMA (과제)", "", "", "", ""]], note: "같은 시드로 한 번에 한 가지씩 추가하며 기록하세요 (종합 연습 D-D)." },
    { type: "flow", title: "큰 모델 사전 훈련의 흔한 설정 (개괄)", nodes: [{ t: "AdamW β₂ 0.95" }, { t: "웜업 수천 스텝" }, { t: "코사인 → 최고점의 10%" }, { t: "클리핑 1.0" }, { t: "가중치 감쇠 0.1" }],
      frames: [{ hl: 0, text: ["β₂ 를 0.999 보다 낮추면 큰 기울기 변화에 빨리 적응", "공개된 여러 LLM 훈련 설정에서 흔한 값"] }, { hl: 3, text: ["부록 D 의 세 기법이 실제 대형 훈련 설정의 핵심 구성 요소"] }] },
    { type: "exercise", id: "D-L", title: "설정 읽기 연습", q: ["어떤 공개 모델 훈련 설정이 'lr 3e-4, warmup 2000 steps, cosine to 3e-5, total 100k steps, grad clip 1.0, wd 0.1' 이라면 ① 1000 스텝 ② 2000 스텝 ③ 51000 스텝의 학습률은? (lr₀=0)"], hint: ["감쇠 p = (51000−2000)/98000 = 0.5"],
      answer: "① 1.5e-4 (웜업 절반) ② 3e-4 (최고점) ③ p=0.5 → 3e-5 + (3e-4 − 3e-5)×0.5 = 1.65e-4" },

    { type: "deriv", title: "혼합 정밀도 훈련 한 스텝 (개념)", lines: [
      { eq: "with torch.autocast(device_type='cuda', dtype=torch.bfloat16):", why: "순전파를 16비트로" },
      { eq: "    loss = calc_loss_batch(...)", why: "행렬 곱이 빨라지고 메모리 절약" },
      { eq: "loss.backward()", why: "기울기는 자동으로 적절한 정밀도" },
      { eq: "clip_grad_norm_ → optimizer.step()", why: "가중치는 float32 로 유지" },
      { eq: "float16 이면 GradScaler 로 손실 배율 조정 필요", why: "bf16 은 보통 불필요" }] },
    { type: "table", title: "훈련 로그에 남길 항목", head: ["항목", "왜", "얼마나 자주"], colW: [3, 5.6, 3.7],
      rows: [["훈련 손실", "학습 진행", "매 스텝 또는 평균"], ["검증 손실", "일반화·과적합", "eval_freq 마다"], ["학습률", "스케줄 확인", "매 스텝"], ["기울기 노름", "폭발·소실 진단", "매 스텝"], ["처리 토큰 수·시간", "속도·비용", "주기적으로"]] },
    { type: "exercise", id: "D-M", title: "로그 CSV 저장", q: ["train_model 이 스텝마다 (step, lr, train_loss, grad_norm) 을 CSV 로 저장하도록 수정하고, pandas 로 읽어 세 그래프를 그리세요."], hint: ["csv.writer 또는 리스트 후 pd.DataFrame.to_csv"],
      answer: "평가: 스텝별 기록의 정확성, 학습률·손실·노름을 같은 x축(step)으로 그려 관계를 설명(예: 학습률 최고점 근처에서 노름이 커짐)." },

    { type: "bullets", title: "부록 D 를 5·7장에 적용하기", bullets: ["5장 사전 훈련: train_model_simple 대신 train_model 사용", "7장 지시 튜닝: 짧은 웜업 + 낮은 peak(5e-5) + 클리핑", "6장 분류: 에포크가 짧아 웜업 효과는 작음, 클리핑은 안전장치로", "부록 E LoRA: 학습률이 상대적으로 커서 웜업이 도움", "실험 기록 양식으로 효과를 숫자로 남기기"] },
    { type: "exercise", id: "D-O", title: "7장에 부록 D 적용", q: ["7장 미세 튜닝에 웜업(전체의 10%) + 코사인 감쇠 + 클리핑을 적용해 1 에포크 훈련하고, 기본 설정과 검증 손실을 비교하세요."], hint: ["peak_lr = 5e-5, initial_lr = 1e-6"],
      answer: "평가: 설정 명시, 같은 시드 비교, 검증 손실 차이 해석(짧은 훈련에서는 차이가 작을 수 있음)." },
  ],

  "A:D.4 train_model 함수": [
    { type: "deriv", title: "train_model 코드 한 줄씩 읽기 ①: 준비", lines: [
      { eq: "train_losses, val_losses, track_tokens_seen, track_lrs = [], [], [], []", why: "기록용 리스트 4개", say: "[강의 대본] 5장보다 학습률 기록 리스트가 하나 늘었습니다." },
      { eq: "peak_lr = optimizer.param_groups[0]['lr']", why: "옵티마이저에 준 lr 을 최고점으로 사용", say: "[강의 대본] 옵티마이저를 만들 때 넣은 학습률이 곧 peak 입니다." },
      { eq: "total_training_steps = len(train_loader) * n_epochs", why: "전체 스텝 수", say: "[강의 대본] 코사인 감쇠의 진행률 계산에 필요합니다." },
      { eq: "lr_increment = (peak_lr - initial_lr) / warmup_steps", why: "웜업 증가량", say: "[강의 대본] 웜업 스텝 수로 나눠 매 스텝 더할 양을 정합니다." }] },
    { type: "deriv", title: "train_model 코드 한 줄씩 읽기 ②: 매 스텝", lines: [
      { eq: "optimizer.zero_grad(); global_step += 1", why: "기울기 초기화, 스텝 증가" },
      { eq: "if global_step < warmup_steps: lr = initial_lr + global_step * lr_increment", why: "웜업 구간" },
      { eq: "else: progress = …; lr = min_lr + (peak_lr - min_lr) * 0.5 * (1 + cos(π·progress))", why: "감쇠 구간" },
      { eq: "for pg in optimizer.param_groups: pg['lr'] = lr", why: "계산한 lr 적용" },
      { eq: "track_lrs.append(lr)", why: "그래프용 기록" }] },
    { type: "deriv", title: "train_model 코드 한 줄씩 읽기 ③: 업데이트와 평가", lines: [
      { eq: "loss = calc_loss_batch(...); loss.backward()", why: "5장과 동일" },
      { eq: "if global_step > warmup_steps: clip_grad_norm_(model.parameters(), max_norm=1.0)", why: "웜업 이후에만 클리핑" },
      { eq: "optimizer.step(); tokens_seen += input_batch.numel()", why: "업데이트, 진행 기록" },
      { eq: "if global_step % eval_freq == 0: evaluate_model(...)", why: "주기적 평가" },
      { eq: "generate_and_print_sample(...)", why: "에포크마다 샘플 생성" }] },
  ],
  "A:D.1 학습률 웜업": [
    { type: "flow", title: "D.1 코드가 하는 일", nodes: [{ t: "n_epochs=15, 9 배치" }, { t: "total_steps = 135" }, { t: "warmup_steps = 27" }, { t: "스텝마다 lr 증가" }, { t: "track_lrs 그래프" }],
      frames: [{ hl: 2, text: ["int(0.2 × 135) = 27"] }, { hl: 4, text: ["0~27 스텝은 직선으로 증가, 이후 일정 (D.1 에서는 웜업만 구현)"] }] },
  ],
  "A:D.2 코사인 감쇠": [
    { type: "flow", title: "D.2 코드가 하는 일", nodes: [{ t: "웜업 구간은 D.1 과 같음" }, { t: "progress 계산" }, { t: "코사인 식으로 lr" }, { t: "그래프: 올라갔다 곡선으로 하강" }],
      frames: [{ hl: 1, text: ["progress = (global_step − warmup_steps) / (total_training_steps − warmup_steps)", "0 에서 1 까지 증가"] }, { hl: 2, text: ["progress 0 → lr = peak", "progress 1 → lr = min_lr"] }] },
  ],
  end: [
    { type: "table", title: "부록 D 치트시트", head: ["기법", "핵심 코드", "기본값"], colW: [3, 6, 3.3],
      rows: [["웜업", "`lr = init + step * inc`", "전체의 10~20%"], ["코사인 감쇠", "`min + (peak-min)*0.5*(1+cos(pi*p))`", "min = peak의 10%"], ["클리핑", "`clip_grad_norm_(model.parameters(), 1.0)`", "1.0"]] },
    { type: "exercise", id: "D-D", title: "종합: 세 기법 효과 분리 실험", level: "종합", q: ["① 기본 ② 웜업만 ③ 웜업+감쇠 ④ 웜업+감쇠+클리핑 네 설정으로 같은 시드에서 훈련해 손실 곡선을 한 그래프에 그리세요.", "어느 기법이 가장 큰 차이를 만들었는지 설명하세요."], hint: ["peak lr 을 크게(예: 0.01) 해야 차이가 잘 보임"],
      answer: "평가: 같은 시드·데이터, 곡선 비교, 큰 학습률에서 웜업 없이는 초반 손실이 튀는 현상, 클리핑의 안정화 효과 관찰. 작은 데이터에서는 차이가 미미할 수 있음을 언급하면 우수." },
  ],
};
