const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/root/.claude/skills/synced/66554555-2c15-468b-82bf-1408cbf33d00_0e8546a9-fbfa-4a78-b27f-51f97c4f73de/pptx/scripts/apply_theme.js");

const THEME = {
  name: "Precool Teal",
  headFontFace: "Malgun Gothic",
  bodyFontFace: "Malgun Gothic",
  colors: {
    dk1: "1F2A30", lt1: "FFFFFF", dk2: "12313D", lt2: "EEF4F1",
    accent1: "1A8A6E", accent2: "4062AA", accent3: "6B7B88", accent4: "C2462E",
    accent5: "D9EBE3", accent6: "E8B04B", hlink: "4062AA", folHlink: "6B7B88",
  },
};
const HEX = { grid: "D5DDD9", axis: "4A5660", green: "1A8A6E", blue: "4062AA", gray: "6B7B88", red: "C2462E", gold: "E8B04B" };

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "태양광 교실 예냉: 복잡한 제어가 필요한가";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "DARK", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.5, w: 8.8, h: 1.5, fontSize: 34, bold: true, color: C.background1, valign: "top", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.2, w: 8.8, h: 1.2, fontSize: 15, color: C.accent5, valign: "top", align: "left" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9.0, h: 0.6, fontSize: 24, bold: true, color: C.text2, valign: "top", align: "left" }, text: "" } },
    { placeholder: { options: { name: "sub", type: "body", x: 0.5, y: 0.88, w: 9.0, h: 0.35, fontSize: 12, color: C.accent3, valign: "top", align: "left" }, text: "" } },
    { text: { text: "건물 제어 시스템 기말 과제 · 태양광 교실 예냉", options: { x: 0.5, y: 5.25, w: 6, h: 0.25, fontSize: 9, color: C.accent3 } } },
  ],
  slideNumber: { x: 9.1, y: 5.25, w: 0.4, h: 0.25, fontSize: 9, color: C.accent3, align: "right" },
});

const th = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 } } });
let n = 0;
const addSec = (t) => pres.addSection({ title: t });
function content(sec, title, sub) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: sec });
  s.addText(title, { placeholder: "title" });
  if (sub) s.addText(sub, { placeholder: "sub" });
  return s;
}
function card(s, x, y, w, h, head, body, opt = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: opt.fill || C.background2 }, line: { color: opt.fill || C.background2 }, objectName: `card-${++n}` });
  s.addText(head, { x: x + 0.2, y: y + 0.15, w: w - 0.4, h: 0.4, fontSize: 15, bold: true, color: opt.headColor || C.accent1, isTextBox: true, margin: 0, valign: "top" });
  s.addText(body, { x: x + 0.2, y: y + 0.6, w: w - 0.4, h: h - 0.75, fontSize: 13, color: C.text1, isTextBox: true, margin: 0, valign: "top", paraSpaceAfter: 4 });
}
function stat(s, x, y, w, big, label, color) {
  s.addText(big, { x, y, w, h: 0.75, fontSize: 36, bold: true, color: color || C.accent1, isTextBox: true, margin: 0 });
  s.addText(label, { x, y: y + 0.78, w, h: 0.6, fontSize: 12, color: C.text1, isTextBox: true, margin: 0, valign: "top" });
}
const axisFont = { catAxisLabelRotate: 0, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  catAxisLabelColor: HEX.axis, valAxisLabelColor: HEX.axis, catAxisLabelFontSize: 10, valAxisLabelFontSize: 9, dataLabelFontSize: 10,
  valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" }, titleColor: HEX.axis, titleFontSize: 12 };

// 1 ---------------------------------------------------------------
addSec("도입");
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "도입" });
s.addText("태양광 교실 예냉,\n복잡한 제어가 필요한가?", { placeholder: "title" });
s.addText("단순 예냉 규칙과 Q-learning 비교 · EnergyPlus 가상 교실 · 설정온도 기반 RC · 제2공학관 실측 PV", { placeholder: "body" });
s.addNotes("이번 과제의 질문은 '예냉이 좋은가'가 아닙니다. 예냉이 효과가 있다는 것은 오래전부터 알려져 있습니다. 질문은 이 교실에서 강화학습 같은 복잡한 제어가 필요한지, 아니면 단순한 예냉 규칙으로 충분한지, 그리고 그 판단 기준이 무엇인지입니다.");

// 2 ---------------------------------------------------------------
s = content("도입", "결론부터: 이 교실은 단순 규칙으로 충분했다", "세 가지 발견 (RC 근사모델 기준, EnergyPlus 재검증 진행 중)");
card(s, 0.5, 1.45, 2.85, 3.5, "1. 언제 식히느냐", "PV 시간(11~13시)에 맞춘 예냉은 효과가 없었다.\n\n재실 전(07~09시) 예냉만 27 °C 초과를 55 → 37 °C·h로 줄였다.");
card(s, 3.575, 1.45, 2.85, 3.5, "2. RL은 규칙으로 수렴", "Q-learning은 예냉을 스스로 찾았다.\n\n전환 비용을 보상에 넣자 '일찍 켜서 유지'로 수렴했고, 07시 고정 규칙과 성능이 같았다.");
card(s, 6.65, 1.45, 2.85, 3.5, "3. PV를 키우면", "실측 비율(×1)에서는 PV가 운전을 바꾸지 못했다.\n\n교실 지붕 규모(×20)로 키우자 RL이 맑은 날만 예냉하기 시작했다. 복잡한 제어가 의미를 갖기 시작하는 지점.");
s.addNotes("먼저 결론입니다. 첫째, 태양광 발전 시간에 맞춰 식히는 것은 효과가 없었고 재실 전 예냉만 효과가 있었습니다. 둘째, Q-learning은 예냉이 필요하다는 것을 스스로 찾았지만, 설비 전환 비용을 넣자 결국 단순한 규칙과 같은 운전으로 수렴했습니다. 셋째, PV를 실측 비율로 넣었을 때는 운전이 바뀌지 않았지만, 교실 지붕 규모로 키우자 RL이 맑은 날에만 예냉하기 시작했습니다. 이 결과는 RC 근사모델 기준이고, EnergyPlus 재검증은 진행 중입니다.");

// 3 ---------------------------------------------------------------
s = content("도입", "선행연구: 질문은 '규칙으로 충분한가'", "예냉 효과 자체는 1990년대부터 알려져 있다");
card(s, 0.5, 1.45, 2.85, 3.5, "예냉은 알려진 기법", "Braun (2003): 효과는 요금제·설비·재실·구조·기후에 좌우\n\nKeeney & Braun (1997): 냉동기 용량 부족 시 예냉으로 피크를 용량의 75%로 제한");
card(s, 3.575, 1.45, 2.85, 3.5, "최적 제어 → 규칙 추출", "May-Ostendorp 외 (2011): MPC 결과에서 뽑은 단순 규칙이 절감의 70~90% 유지\n\nDomahidi 외 (2014): MPC 데이터에서 결정 규칙을 학습");
card(s, 6.65, 1.45, 2.85, 3.5, "RL의 한계", "Wang & Hong (2020): 데이터 요구량, 안전성·강건성 문제\n\nArroyo 외 (2022): 순수 RL은 쾌적 제약을 보장하기 어려움");
s.addNotes("예냉의 효과 자체는 Braun의 리뷰와 Keeney와 Braun의 실건물 시험에서 이미 보였습니다. 특히 Keeney와 Braun은 냉방 용량이 부족할 때 예냉으로 버틴 사례라 우리 교실 상황과 같습니다. 또 최적 제어를 돌린 뒤 그 결과를 단순한 규칙으로 뽑아 쓰는 연구가 있습니다. 그래서 이 과제는 RL이 무엇을 찾는지 보고, 그것이 단순 규칙과 같다면 그 자체를 결론으로 삼습니다.");

// 4 ---------------------------------------------------------------
addSec("방법");
s = content("방법", "EnergyPlus → RC → Q-learning → EnergyPlus", "강의 11주차 33장 '보정된 모델에서 배우고 옮긴다'의 구조");
const steps = [["EnergyPlus", "48 m² · 30인 교실\n인천 TMYx 기상\n냉방 6.5 kW, COP 3"], ["RC 식별", "공기·구조체 2상태\n7/6~8/2 학습\n8/3~8/9 검증"], ["Q-learning", "RC 안에서 학습\n40만 일 경험\n시드 3개"], ["EnergyPlus 재검증", "학습된 스케줄을\n다시 재생\n(진행 중)"]];
steps.forEach(([h, b], i) => {
  const x = 0.5 + i * 2.3;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.6, w: 1.95, h: 2.2, rectRadius: 0.08, fill: { color: i === 3 ? C.accent5 : C.background2 }, line: { color: i === 3 ? C.accent1 : C.background2, dashType: i === 3 ? "dash" : "solid", width: 1 }, objectName: `flow-${i}` });
  s.addText(h, { x: x + 0.15, y: 1.75, w: 1.65, h: 0.5, fontSize: 14, bold: true, color: C.accent1, isTextBox: true, margin: 0 });
  s.addText(b, { x: x + 0.15, y: 2.3, w: 1.65, h: 1.4, fontSize: 12, color: C.text1, isTextBox: true, margin: 0, valign: "top" });
  if (i < 3) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.0, y: 2.55, w: 0.25, h: 0.3, fill: { color: C.accent3 }, line: { color: C.accent3 }, objectName: `arrow-${i}` });
});
s.addText("실측 PV: 제2공학관 인버터 시간별 발전량 · 교실 환산 ×1(건물 비율 0.00484)과 ×20(교실 지붕 규모) 두 경우 · 2026-07-06 ~ 08-09 평일", { x: 0.5, y: 4.1, w: 9, h: 0.6, fontSize: 12, color: C.text1, isTextBox: true, margin: 0 });
s.addNotes("흐름은 네 단계입니다. EnergyPlus로 가상 교실을 만들고, 그 결과로 3주차의 설정온도 기반 RC 모델을 식별합니다. Q-learning은 수십만 일을 겪어야 해서 EnergyPlus로는 학습할 수 없으므로 RC 안에서 학습합니다. 마지막으로 학습된 스케줄을 다시 EnergyPlus에 넣어 검증합니다. 이 마지막 단계는 아직 진행 중입니다.");

s = content("방법", "가상 교실 입력 조건 (GPT IDF 기준)", "README에 근거가 없는 값은 가정값 · 최상층 모서리 교실에 해당하는 형태");
s.addTable([
  [th("구분"), th("입력값"), th("비고")],
  ["형태", "8 × 6 × 3 m (48 m²) · 외벽 4면과 지붕 외기 노출 · 바닥 단열 경계", "최상층 모서리 교실"],
  ["외피", "벽·지붕 U ≈ 0.37 W/m²K · 남측 창 4.2 m² (U 2.6, SHGC 0.45)", "차양 없음"],
  ["내부 발열", "30명 × 120 W · 조명 8 W/m² · 기기 8 W/m²", "평일 09~18시, 점심 공백 없음"],
  ["침기 · 환기", "침기 0.3회/h (상시) · 외기 6.5 L/s·인 (재실 중, 약 4.9회/h)", "열회수 없음 · 환기량 근거 확인 필요"],
  ["냉방", "IdealLoads · 최대 6.5 kW · SHR 0.75 · COP 3 · 급기 13 °C · 26 °C", "실제 기기 특성 미반영"],
  ["기상", "인천 TMYx · 7/6~8/9 · 15분 간격", "PV는 제2공학관 실측"],
], { x: 0.5, y: 1.4, w: 9.0, colW: [1.3, 5.0, 2.7], fontSize: 11, color: "1F2A30", border: { type: "solid", color: "D5DDD9", pt: 0.75 }, rowH: 0.46, valign: "middle", fontFace: "Malgun Gothic" });
s.addText("어림 현열 부하: 재실자 ≈ 2 kW + 환기 ≈ 1.4 kW + 조명·기기 0.8 kW + 창 일사 ≈ 0.7 kW + 외피·침기 ≈ 0.6 kW ≈ 5.5 kW > 현열 한도 약 4.9 kW", { x: 0.5, y: 4.75, w: 9.0, h: 0.4, fontSize: 11, bold: true, color: C.accent4, isTextBox: true, margin: 0 });
s.addNotes("가상 교실 입력값입니다. GPT가 만든 IDF에서 그대로 읽었고, README에 근거가 없는 값은 가정값입니다. 외벽 네 면과 지붕이 모두 외기에 닿고 바닥만 막혀 있어서 최상층 모서리 교실에 해당합니다. 맑은 오후를 기준으로 어림하면 현열 부하가 약 5.5 kW로, 6.5 kW에 현열비 0.75를 곱한 현열 한도 약 4.9 kW를 넘습니다. 가장 큰 원인은 30명의 발열과 환기 외기입니다. 그래서 일반 냉방에서도 27도를 넘는 시간이 생기고, 미리 식혀 두는 예냉이 효과를 냅니다. 환기량 1인당 6.5 L/s는 국내 기준과 대조가 필요합니다.");

// 5 ---------------------------------------------------------------
s = content("방법", "비교한 운전 다섯 가지", "모두 같은 교실, 같은 기상, 같은 실측 PV");
s.addTable([
  [th("운전"), th("냉방 설정"), th("무엇을 보려고")],
  ["S0 일반 냉방", "재실 09~18시 26 °C", "기준"],
  ["S2 재실 중 예냉 (GPT)", "11~13시 24.5 °C, 나머지 26 °C", "PV 시간에 맞춰 식히면?"],
  ["S1 재실 전 예냉", "07~09시 24.5 °C, 이후 26 °C", "사람 오기 전 식히면?"],
  ["RL 15분 결정", "15분마다 {끔, 24.5, 25.5, 26}", "학습으로 시점을 찾으면?"],
  ["RL 1시간 + 전환 비용", "1시간마다 결정, 변경 1회 300원", "설비 부담을 넣으면?"],
], { x: 0.5, y: 1.45, w: 9.0, colW: [2.6, 3.4, 3.0], fontSize: 13, color: "1F2A30", border: { type: "solid", color: "D5DDD9", pt: 0.75 }, rowH: 0.48, valign: "middle", fontFace: "Malgun Gothic" });
s.addNotes("비교한 운전은 다섯 가지입니다. S2는 GPT로 먼저 해 본 재실 중 예냉이고, S1은 사람이 오기 전에 식히는 진짜 예냉입니다. RL은 두 가지로, 15분마다 자유롭게 바꾸는 버전과 1시간마다 결정하면서 설정 변경에 비용을 매긴 버전입니다.");

// 6 ---------------------------------------------------------------
addSec("결과");
s = content("결과", "EnergyPlus: 피크는 냉방 용량 상한이 정했다", "6.5 kW 한도에서는 모든 운전의 1시간 평균 수전 피크가 2.931 kW로 같았다");
s.addChart(pres.charts.BAR, [
  { name: "용량 한도 6.5 kW", labels: ["일반 냉방", "재실 중 예냉(11시)"], values: [2.931, 2.931] },
  { name: "한도 해제", labels: ["일반 냉방", "재실 중 예냉(11시)"], values: [4.140, 4.538] },
], { x: 0.5, y: 1.4, w: 5.2, h: 3.6, barDir: "col", barGrouping: "clustered", chartColors: [HEX.gray, HEX.green], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
  showLegend: true, legendPos: "b", legendFontSize: 10, legendFontFace: "+mn-lt", showTitle: true, title: "최대 1시간 평균 수전전력 (kW)", valAxisMinVal: 0, valAxisMaxVal: 5, ...axisFont });
stat(s, 6.1, 1.5, 3.4, "50 / 216 h", "한도 조건, 일반 냉방도 재실 중 27 °C를 넘은 시간", HEX.red);
stat(s, 6.1, 3.0, 3.4, "2.17 + 0.77", "냉방 상한(6.5 kW ÷ COP 3) + 조명·기기 = 2.93 kW", HEX.gray);
s.addNotes("GPT로 먼저 돌린 EnergyPlus 결과입니다. 용량 한도가 있을 때 모든 운전의 피크가 2.931 킬로와트로 같았는데, 이 값은 냉방 상한 2.17과 조명·기기 0.77의 합입니다. 즉 피크는 운전 방식이 아니라 설비 용량이 정했습니다. 일반 냉방도 재실 216시간 중 50시간이 27도를 넘었으니 쾌적 조건이 같지 않은 비교였습니다. 한도를 풀면 재실 중 예냉은 오히려 피크를 키웠습니다.");

// 7 ---------------------------------------------------------------
s = content("결과", "RC 식별: 공기는 40분, 구조체는 53시간", "EnergyPlus 7/6~8/2로 계수를 맞추고 8/3~8/9로 검증 · 검증 실온 MAE 0.55~0.63 °C");
s.addImage({ path: "rc-validation-mae.png", x: 0.5, y: 1.4, w: 5.4, h: 3.04, altText: "학습·검증 구간 실온 MAE 막대그래프" });
stat(s, 6.3, 1.45, 3.2, "≈ 40분", "공기 노드 시정수 (15분 ÷ (외기 0.033 + 구조체 0.331))");
stat(s, 6.3, 2.95, 3.2, "≈ 53시간", "구조체 노드 시정수 (15분 ÷ (0.0020 + 0.0027))", HEX.blue);
s.addText("RC 계수에서 계산한 값 · 물리 어림(IDF 벽체) 14~27시간 · 실측 건물 반응 ≈ 18시간", { x: 6.3, y: 4.45, w: 3.2, h: 0.4, fontSize: 10, color: C.accent3, isTextBox: true, margin: 0 });
s.addNotes("3주차에서 배운 시정수로 RC 계수를 읽으면, 공기 노드는 약 40분, 구조체 노드는 약 53시간입니다. 구조체가 이렇게 느리면 두 시간 예냉으로 구조체에 저장되는 냉열은 아주 적고, 예냉 효과는 주로 공기와 내부 표면을 미리 식혀 아침 기동 부하를 줄이는 데서 옵니다. 다만 이 값은 온도 예측을 맞추도록 식별한 계수에서 나온 것입니다. IDF 벽체로 물리 어림을 하면 14~27시간이고, 다음 장의 실측 건물 반응은 약 18시간이었습니다. 식별 데이터에 재실 전 냉방이 없어서 구조체 열용량과 외기 연결이 함께 크게 잡혔고, 예냉 효과를 정하는 구조체-공기 열전도 539 W/K는 물리 어림 430~870 W/K와 맞습니다.");

s = content("결과", "실측 대조: 건물은 약 18시간 시정수로 외기에 반응한다", "서울 ASOS 기온·일사 + 제2공학관 계량기 · 평일 10~18시 · 시정수 τ 보정 방법(외기 지수이동평균) 적용");
s.addImage({ path: "measured_check.png", x: 0.5, y: 1.3, w: 9.0, h: 3.44, altText: "외기 지수이동평균 시정수별 건물 전력 설명력과 PV 실측 대 기상청 일사 산점도" });
s.addText("왼쪽: τ ≈ 18 h에서 설명력 최대 → 물리 어림(14~27 h) 안, RC 식별값 53 h보다 짧다 · 오른쪽: PV 실측이 기상청 일사와 r = 0.975로 일치 (데이터 검증)", { x: 0.5, y: 4.78, w: 9.0, h: 0.42, fontSize: 11, color: C.text1, isTextBox: true, margin: 0 });
s.addNotes("실측 데이터로 모델을 대조한 결과입니다. 기상청 서울 관측소의 실측 기온과 일사를 받아, 제2공학관 평일 낮 전력을 외기온도의 지수이동평균, 일사, 시각으로 설명해 봤습니다. 이 지수이동평균의 시정수를 바꿔 가며 설명력이 가장 큰 값을 찾는 방법은 시정수 보정 자료의 방법과 같습니다. 약 18시간에서 설명력이 가장 컸고, 이 값은 IDF 벽체로 어림한 14~27시간 안에 있으며 RC 식별값 53시간보다 짧습니다. 즉 RC의 구조체 시정수는 실제보다 길게 잡혔을 가능성이 큽니다. 다만 건물 전력에는 실험장비 등 다른 부하가 섞여 있어 설명력은 0.47 정도입니다. 오른쪽은 PV 실측이 기상청 일사와 상관 0.975로 잘 맞아, PV 데이터 자체가 믿을 만하다는 확인입니다.");

// 8 ---------------------------------------------------------------
s = content("결과", "Q-learning 설정: 강의의 세 가지 실패를 미리 막았다", "11주차 31장 '첫 시도는 실패했다 — 그리고 고친 것'을 반영");
s.addTable([
  [th("MDP 요소"), th("설정")],
  ["상태", "시각(06~18시), 실온 0.5 °C 구간, 구조체 1 °C 구간, 그날 PV 맑음/흐림"],
  ["행동", "냉방 설정 {끔, 24.5, 25.5, 26 °C}"],
  ["보상", "−수전 kWh × 요금(강의 예제 100/160/240원, 시간대 배치는 가정) − 27 °C 초과 1,000원/°C·h(가정)"],
  ["할인율 · 학습", "γ = 0.995, 학습률 1/n^0.7, ε 1 → 0.05"],
], { x: 0.5, y: 1.4, w: 5.6, colW: [1.4, 4.2], fontSize: 12, color: "1F2A30", border: { type: "solid", color: "D5DDD9", pt: 0.75 }, rowH: 0.5, valign: "middle", fontFace: "Malgun Gothic" });
card(s, 6.4, 1.4, 3.1, 3.5, "강의 실패 → 대응", "① 하루만 보고 배움 → 여러 날을 이어 학습\n② 구조체 온도를 못 봄 → 상태에 추가\n③ 가 본 적 없는 상태 → 시작 날짜·온도 무작위");
s.addNotes("강화학습 설정은 11주차 사례를 그대로 따랐고, PV 정보를 상태에 넣은 것만 확장했습니다. 강의에서 첫 시도가 실패한 세 가지 이유를 미리 반영했습니다. 하루 끝만 보지 않도록 여러 날을 이어 학습했고, 구조체 온도를 상태에 넣었고, 시작 조건을 무작위로 해서 처음 보는 상태를 줄였습니다.");

// 9 ---------------------------------------------------------------
s = content("결과", "보상에 없는 설비 부담은 RL이 신경 쓰지 않는다", "15분 결정 RL은 하루 34번 설정을 바꿨다 → 전환 비용을 넣자 3.8번");
s.addImage({ path: "rl_day_smooth.png", x: 0.5, y: 1.35, w: 5.85, h: 3.9, altText: "7월 13일 운전별 실온과 냉방 설정온도" });
stat(s, 6.7, 1.5, 2.8, "34 → 3.8", "하루 설정 변경 횟수 (시드 3개 평균)", HEX.red);
s.addText("11주차 34장\n'보상은 쓴 그대로 해석된다'\n\n전환 비용(1회 300원)은 가정값", { x: 6.7, y: 3.1, w: 2.8, h: 1.6, fontSize: 12, color: C.text1, isTextBox: true, margin: 0, valign: "top" });
s.addNotes("처음 RL은 15분마다 설정을 바꿔 하루 34번이나 운전을 바꿨습니다. 실제 설비라면 압축기 단주기 운전으로 수명과 효율이 떨어집니다. 모델에도 보상에도 그 비용이 없으니 RL은 신경 쓰지 않은 것입니다. 1시간마다 결정하고 변경 1회에 300원을 매기자 하루 3.8번으로 줄었고, 운전은 '6시에 켜서 하루 종일 유지'로 단순해졌습니다. 300원은 제가 정한 가정입니다.");

// 10 --------------------------------------------------------------
s = content("결과", "RL은 07시 고정 예냉과 같은 수준에 도달했다", "RC 근사모델, 평일 25일 · RL은 시드 3개 평균 · RL 1h = 1시간 결정 + 전환 비용");
const pol = ["S0", "S2", "RL 15분", "RL 1h", "S1 07시"];
s.addChart(pres.charts.BAR, [{ name: "27 °C 초과", labels: pol, values: [54.7, 54.4, 46.3, 37.3, 37.2] }],
  { x: 0.5, y: 1.4, w: 4.4, h: 3.7, barDir: "col", chartColors: [HEX.gray, HEX.gray, HEX.gold, HEX.green, HEX.blue], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0",
    showLegend: false, showTitle: true, title: "재실 중 27 °C 초과 (°C·h, 25일)", valAxisMinVal: 0, valAxisMaxVal: 65, ...axisFont });
s.addChart(pres.charts.BAR, [{ name: "목적함수", labels: pol, values: [5571, 5618, 5441, 5112, 5056] }],
  { x: 5.1, y: 1.4, w: 4.4, h: 3.7, barDir: "col", chartColors: [HEX.gray, HEX.gray, HEX.gold, HEX.green, HEX.blue], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "#,##0",
    showLegend: false, showTitle: true, title: "요금 + 불쾌 페널티 (원/일)", valAxisMinVal: 4500, valAxisMaxVal: 5800, ...axisFont });
s.addNotes("왼쪽은 재실 중 27도를 넘은 정도, 오른쪽은 요금과 불쾌 페널티를 합한 목적함수입니다. 일반 냉방과 재실 중 예냉은 거의 같고, 전환 비용을 넣은 RL은 07시 고정 예냉과 거의 같은 수준입니다. 강의에서 RL이 설정온도 추종보다는 낫고 LP에는 못 미쳤던 것처럼, 여기서도 RL은 예냉이 필요하다는 것은 찾았지만 사람이 정한 단순한 규칙을 넘지는 못했습니다. 오른쪽 축은 4,500원부터 시작합니다.");

// 11 --------------------------------------------------------------
s = content("결과", "날마다 다르게 켜도 더운 날과는 무관했다", "RL(전환 비용, 시드 3)의 냉방 시작 시각 vs 그날 최고 외기온도");
const tmax = [23.8, 24.8, 24.9, 26.3, 26.4, 26.6, 26.9, 26.9, 26.9, 27.2, 27.3, 27.3, 27.4, 27.5, 27.8, 27.9, 28.0, 28.1, 28.4, 29.0, 29.2, 29.5, 29.8, 30.6, 31.3];
const start = [8, 6, 8, 8, 6, 6, 8, 6, 6, 8, 6, 9, 6, 8, 6, 7, 6, 7, 8, 6, 6, 9, 6, 6, 6];
s.addChart(pres.charts.SCATTER, [{ name: "최고 외기온도", values: tmax }, { name: "RL 냉방 시작 시각", values: start }, { name: "S1 07시 예냉", values: tmax.map(() => 7) }],
  { x: 0.5, y: 1.4, w: 5.6, h: 3.7, chartColors: [HEX.green, HEX.gray], lineSize: 0, lineDataSymbolSize: 8, showLegend: true, legendPos: "b", legendFontSize: 10, legendFontFace: "+mn-lt",
    showTitle: false, valAxisMinVal: 5, valAxisMaxVal: 10, valAxisTitle: "냉방 시작 시각 (시)", showValAxisTitle: true, catAxisTitle: "그날 최고 외기온도 (°C)", showCatAxisTitle: true,
    valAxisTitleFontSize: 10, catAxisTitleFontSize: 10, valAxisTitleColor: HEX.axis, catAxisTitleColor: HEX.axis, valAxisTitleFontFace: "+mn-lt", catAxisTitleFontFace: "+mn-lt", ...axisFont });
card(s, 6.4, 1.4, 3.1, 3.7, "왜 적응하지 못했나", "상태에 날씨 예보가 없다. RL은 그날이 더울지 모른 채 실온·구조체 온도만 보고 결정한다.\n\n그래서 고정 규칙과 성능이 같고, 이 조건에서는 적응형 제어의 이득이 작다.");
s.addNotes("RL이 날마다 다르게 켜기는 합니다. 6시부터 9시까지 바뀝니다. 그런데 그날 최고기온과는 관계가 없습니다. 예를 들어 최고 23.8도인 서늘한 날은 8시에, 31.3도인 날은 6시에 켰지만, 29.5도인 날은 9시에 켰습니다. 상태에 날씨 예보가 없기 때문입니다. 그래서 고정 규칙과 성능이 같았고, 이 조건에서는 적응형 제어의 이득이 작다는 근거가 됩니다.");

// PV section ------------------------------------------------------
addSec("PV");
s = content("PV", "PV 환산: ×1은 건물 비율, ×20은 교실 지붕", "환산 계산은 맞지만, '교실도 건물과 같은 PV 비율'이라는 가정 때문에 작게 나온다");
stat(s, 0.5, 1.5, 2.9, "5.6 %", "제2공학관 PV(30 kW × 3대, 2015 설치) 발전량 ÷ 건물 사용량 (평균 213 kW)", HEX.gray);
stat(s, 3.55, 1.5, 2.9, "0.32 kW", "×1: 교실 에너지 비율(0.00484)로 나눈 PV 피크 · 냉방 전력의 약 1/7", HEX.gray);
stat(s, 6.6, 1.5, 2.9, "6.3 kW", "×20: 교실 바닥(48 m²)만 한 지붕 PV를 가정한 피크 (추정)", HEX.green);
card(s, 0.5, 3.1, 9.0, 1.85, "왜 두 경우를 보나", "×1은 실측을 그대로 나눈 값이라 정직하지만, 건물 전체 PV가 사용량의 5.6%뿐이라 교실 몫도 작다.\n×20은 '교실 지붕에 PV가 있다면'이라는 시나리오다. PV가 냉방 전력(약 2 kW)보다 커질 때 운전이 바뀌는지 본다.");
s.addNotes("처음 결과에서 PV 영향이 거의 없었던 이유는 환산 가정 때문입니다. 0.00484는 교실 24일 에너지 593.9 kWh를 건물 전체 122,821 kWh로 나눈 값입니다. 계산은 맞지만, 제2공학관 PV는 90 kW급이고 건물은 하루 평균 213 kW, 밤에도 150 kW 넘게 쓰는 건물이라 PV가 사용량의 5.6%뿐입니다. PV 자체는 정상으로, 최대 65 kW, 평균 하루 3.2 kWh/kW를 냈습니다. 그래서 교실에 같은 비율을 주면 피크 0.32 kW로 작아집니다. 그래서 교실 지붕에 PV가 있다고 가정한 20배 시나리오를 따로 봤습니다. 이때 피크는 6.3 kW로 냉방 전력보다 큽니다. 지붕 용량은 제가 추정한 값입니다. 계절은 냉방 부하와 PV가 둘 다 큰 여름을 택했고, 장마로 맑은 날이 적다는 점은 감안해야 합니다.");

s = content("PV", "제2공학관 PV는 매달 사용량의 10% 미만", "실측 2025.10~2026.08 · 하루 단위 집계(PV 누적값 일차분, 계량기 평균 kW × 24) · 전체 6.6%");
s.addImage({ path: "monthly_2eng.png", x: 0.5, y: 1.3, w: 6.3, h: 3.08, altText: "제2공학관 월별 하루 평균 사용량과 PV 발전량, 발전량/사용량 비율" });
card(s, 7.0, 1.3, 2.5, 3.6, "읽는 법", "봄(3~5월) 9%로 최고: PV는 좋고 냉방은 아직\n\n7월 6%: 장마로 PV 감소, 냉방 증가\n\n겨울 사용량 최대: 난방 부하로 추정\n\n월 단위든 시간 단위든 PV가 남는 때가 없다");
s.addNotes("제2공학관의 월별 실측입니다. 계량기에 같은 값이 반복 기록된 시간이 있어서, PV는 누적값의 하루 차이로, 건물 사용량은 그날 평균 kW에 24를 곱해 하루 단위로 집계했습니다. 발전량은 사용량의 4~9%이고 전체 기간 6.6%입니다. 봄이 가장 높고, 장마가 있는 7월은 낮습니다. 논문에서 월 발전량이 사용량을 넘는 사례는 지붕을 꽉 채운 잠재량이고, 여기는 실제 설치된 90 kW급이라 차이가 큽니다.");

s = content("PV", "캠퍼스의 다른 PV 건물도 2~5%였다", "PV가 설치된 6개 계량 단위, 실측 하루 단위 집계 · 여름 = 2026-07-06 ~ 08-09");
s.addTable([
  [th("건물"), th("계량"), th("PV 설비"), th("평균 사용"), th("전체"), th("여름")],
  ["제2공학관", "단독", "90 kW", "197 kW", "6.6 %", "6.3 %"],
  ["운동장", "단독", "26 kW", "68 kW", "4.8 %", "4.5 %"],
  ["학생회관(사회대)", "백남학술정보관과 묶음 *", "100 kW", "333 kW", "3.1 %", "1.9 %"],
  ["국제관", "신소재 타건물·박물관과 묶음", "100 kW", "428 kW", "2.9 %", "2.0 %"],
  ["학생복지관", "단독 (26.3월부터)", "20 kW", "156 kW", "2.1 %", "1.5 %"],
  ["미래교육관·간호대", "HIT 본동", "25 kW", "286 kW", "1.1 %", "0.9 %"],
], { x: 0.5, y: 1.4, w: 9.0, colW: [1.9, 2.7, 1.0, 1.2, 1.1, 1.1], fontSize: 11, color: "1F2A30", border: { type: "solid", color: "D5DDD9", pt: 0.75 }, rowH: 0.42, valign: "middle", fontFace: "Malgun Gothic" });
s.addText("비율 = PV 발전량 ÷ 사용량 · 묶음 계량은 실제보다 낮게 나옴 · * 매칭은 추정 · PV 설비 용량은 태그 표 기준(불확실) · 미래자동차공학관은 대응 계량기 없음\n비교: 대형 건물 지붕 PV 기여 2~9%, 캠퍼스 지붕 잠재량 기준 자급률 약 35% (Gao 외 2024)", { x: 0.5, y: 4.45, w: 9.0, h: 0.7, fontSize: 10, color: C.accent3, isTextBox: true, margin: 0 });
s.addNotes("제2공학관만의 특성인지 확인하려고, PV가 설치된 다른 계량 단위도 같은 방식으로 계산했습니다. 모두 2~5%였고 제2공학관이 오히려 가장 높았습니다. 일부 계량기는 여러 건물을 묶어 재기 때문에 실제 비율보다 낮게 나옵니다. 문헌에서도 대형 건물의 지붕 PV 기여는 수 %이고, 캠퍼스 지붕을 다 쓴 잠재량으로도 자급률이 약 35% 수준입니다. 그래서 현재 캠퍼스 PV는 요금을 조금 줄이는 역할이고, 운전 전략을 바꿀 규모는 아닙니다.");

s = content("PV", "PV가 남기 시작해야 부하 이동이 의미를 갖는다", "PV 규모에 따른 자가소비율·자급률 (Luthander 외 2015의 정의) · 왼쪽 실측, 오른쪽 RC 모의");
s.addImage({ path: "sc_ss_curve.png", x: 0.5, y: 1.3, w: 9.0, h: 3.44, altText: "PV 규모에 따른 자가소비율과 자급률 곡선: 제2공학관 전체와 가상 교실" });
s.addText("제2공학관: 자가소비율 100%, 자급률 5.6% → PV가 남는 시간이 없다 · 교실: ×10부터 자가소비율이 꺾이고, 07시 예냉은 버려지던 아침 PV를 써서 83 → 97%", { x: 0.5, y: 4.78, w: 9.0, h: 0.42, fontSize: 11, color: C.text1, isTextBox: true, margin: 0 });
s.addNotes("PV 자가소비 연구에서 흔히 쓰는 그림입니다. 가로축은 PV 규모, 세로축은 PV 중 바로 쓴 비율인 자가소비율과 사용량 중 PV로 채운 비율인 자급률입니다. PV가 작으면 자가소비율이 100%이고 자급률이 PV 크기만큼 오르다가, PV가 남기 시작하면 자가소비율이 꺾이고 자급률은 포화됩니다. 제2공학관은 맨 왼쪽 끝이라 PV가 남는 시간이 없습니다. 교실은 10배부터 자가소비율이 꺾이고 20배에서는 교차점을 넘는데, RL이 20배에서 처음으로 맑은 날을 구분한 것과 맞습니다. PV가 남아야 부하를 옮길 이유가 생기기 때문입니다. 또 07시 예냉은 재실 전에 버려지던 아침 PV를 써서 자가소비율을 83%에서 97%로 올렸습니다.");

s = content("PV", "PV를 40배까지 키워도 최선의 규칙은 바뀌지 않았다", "RC 근사모델, 평일 25일 · 목적함수 = 요금 + 27 °C 초과 1,000원/°C·h");
const sc = ["×1", "×5", "×10", "×20", "×40"];
s.addChart(pres.charts.BAR, [
  { name: "S0 일반", labels: sc, values: [5570, 4680, 3798, 3133, 2719] },
  { name: "S2 11~13시", labels: sc, values: [5620, 4731, 3836, 3145, 2710] },
  { name: "S1 07시 예냉", labels: sc, values: [5056, 4065, 3131, 2454, 2027] },
], { x: 0.5, y: 1.4, w: 5.6, h: 3.7, barDir: "col", barGrouping: "clustered", chartColors: [HEX.gray, HEX.gold, HEX.blue], showValue: false,
  showLegend: true, legendPos: "b", legendFontSize: 10, legendFontFace: "+mn-lt", showTitle: true, title: "목적함수 (원/일)", valAxisMinVal: 0, ...axisFont });
card(s, 6.4, 1.4, 3.1, 3.7, "PV가 바꾼 것", "요금은 크게 줄었지만 순위는 그대로: S1이 항상 최선\n\n×20에서 일반 냉방의 피크가 09시 → 17시로 이동 (낮 부하는 PV가 덮고 해 질 무렵이 남음)\n\nS2는 흐린 날에도 11시에 당겨 식혀 피크 2.77 kW가 그대로");
s.addNotes("PV를 1배부터 40배까지 키워 봤습니다. 요금은 크게 줄지만 세 운전의 순위는 바뀌지 않았습니다. 대신 변화가 두 가지 있습니다. 20배에서는 일반 냉방의 하루 피크가 아침 9시에서 저녁 5시로 옮겨 갑니다. 낮 부하는 PV가 덮고 해 질 무렵만 남기 때문입니다. 그리고 11~13시 예냉은 흐린 날에도 당겨 식히기 때문에 피크가 줄지 않았습니다.");

s = content("PV", "×20에서 RL은 맑은 날만 예냉하는 법을 배웠다", "06~08시에 냉방을 켠 날의 비율 (RL 1h, 시드 3개 합산, 맑음 13일 · 흐림 12일)");
s.addChart(pres.charts.BAR, [
  { name: "맑은 날", labels: ["06시", "07시", "08시"], values: [77, 79, 92] },
  { name: "흐린 날", labels: ["06시", "07시", "08시"], values: [14, 17, 28] },
], { x: 0.5, y: 1.4, w: 4.3, h: 3.7, barDir: "col", barGrouping: "clustered", chartColors: [HEX.gold, HEX.gray], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0",
  showLegend: true, legendPos: "b", legendFontSize: 10, legendFontFace: "+mn-lt", showTitle: true, title: "냉방을 켠 날 비율 (%)", valAxisMinVal: 0, valAxisMaxVal: 100, ...axisFont });
s.addTable([
  [th("PV ×20"), th("27 °C 초과"), th("피크"), th("목적함수")],
  ["S0 일반", "54.7", "2.38", "3,135"],
  ["S3 맑은 날만 11~13시", "54.5", "2.37", "3,125"],
  ["S1 07시 예냉", "37.2", "2.14", "2,455"],
  ["S4 07시 + 맑은 날 오후", "37.3", "2.14", "2,453"],
  ["RL 1h (시드 3 평균)", "34.6", "2.46", "2,413"],
], { x: 5.0, y: 1.4, w: 4.5, colW: [1.95, 0.9, 0.7, 0.95], fontSize: 11, color: "1F2A30", border: { type: "solid", color: "D5DDD9", pt: 0.75 }, rowH: 0.42, valign: "middle", fontFace: "Malgun Gothic" });
s.addText("단위: °C·h(25일), kW, 원/일 · RL 이득은 S1 대비 약 2%\n주의: 이 25일은 우연히 맑은 날이 더 더웠다 (최고 28.2 vs 27.0 °C)", { x: 5.0, y: 4.05, w: 4.5, h: 0.75, fontSize: 10, color: C.accent3, isTextBox: true, margin: 0 });
s.addNotes("PV를 20배로 키우자 처음으로 RL이 날씨에 따라 다르게 움직였습니다. 맑은 날은 6~8시에 미리 식혔고, 흐린 날은 대부분 껐습니다. 이유는 두 가지입니다. 첫째, 맑은 날 아침에는 PV가 예냉 전기를 거의 다 덮어서 수전이 0.01 kWh뿐입니다. 남는 PV는 팔 수 없다고 가정했으니, 그 PV로 식히는 것은 공짜입니다. 흐린 날에는 하루 약 1 kWh를 사 와야 해서 약 120원이 듭니다. 둘째, 이 25일 표본에서는 우연히 맑은 날이 더 더웠습니다. 흐린 날은 예냉을 안 해도 27도를 거의 넘지 않아서 예냉의 쾌적 이득이 없었습니다. PV는 실측이고 기상은 대표기상이라 원래 서로 관계가 없는데, 표본이 작아 이렇게 된 것입니다. 그래서 맑음 표시가 예보 역할을 일부 했을 수 있습니다. RL은 쾌적성에서 07시 예냉보다 조금 나았지만 목적함수 차이는 약 2%입니다. 맑은 날을 아는 규칙 S3, S4도 만들어 봤는데, 그 정보는 흐린 날 손해를 피하는 데만 쓰였고 오후에 PV로 추가 저장하는 것은 거의 이득이 없었습니다. 즉 PV가 충분히 크면 적응형 제어가 의미를 갖기 시작하지만, 이 교실에서는 아직 이득이 작습니다.");

// 12 --------------------------------------------------------------
addSec("결론");
s = content("결론", "복잡한 제어가 필요해지는 조건", "PV 규모만 경계선에 가까웠다");
s.addTable([
  [th("판단 기준"), th("이 교실"), th("복잡한 제어가 필요해지는 경우")],
  ["냉방 용량 여유", "부족 (6.5 kW에서 피크 고정)", "여유가 있어 시점 선택이 피크를 바꿀 때"],
  ["구조체 시정수", "≈ 53시간 (2시간 예냉으로 저장 적음)", "중간 시정수로 몇 시간 저장이 유효할 때"],
  ["PV 규모", "×1: 피크 0.32 kW, 운전 불변\n×20: 6.3 kW, RL이 맑음/흐림 구분", "PV가 냉방 부하보다 커서 시간대 이동이 의미 있을 때"],
  ["예보 활용", "RL 상태에 예보 없음", "날마다 더위·일사가 크게 달라 적응이 필요할 때"],
], { x: 0.5, y: 1.45, w: 9.0, colW: [1.9, 3.3, 3.8], fontSize: 12, color: "1F2A30", border: { type: "solid", color: "D5DDD9", pt: 0.75 }, rowH: 0.55, valign: "middle", fontFace: "Malgun Gothic" });
s.addText("결론: RL·MPC를 돌려 보고 결과가 단순하면, 현장에는 그 규칙을 쓴다 (규칙 추출 문헌과 같은 결론)", { x: 0.5, y: 4.45, w: 9, h: 0.5, fontSize: 14, bold: true, color: C.accent1, isTextBox: true, margin: 0 });
s.addNotes("정리하면 복잡한 제어가 필요한지는 네 가지로 판단할 수 있습니다. 이 교실은 용량이 부족하고, 구조체가 매우 느리고, 예보를 쓰지 않았기 때문에 단순 규칙 쪽이었습니다. PV만은 예외로, 지붕 규모로 키우면 RL이 날씨에 따라 다르게 움직이기 시작했습니다. 다만 그 이득은 아직 작습니다. 그래서 최적 제어나 RL을 돌려 보고 결과가 단순하면 현장에는 그 규칙을 쓰는 것이 합리적이라는 결론입니다. 이것은 MPC 규칙 추출 문헌과 같은 결론입니다.");

// 13 --------------------------------------------------------------
s = content("결론", "한계와 남은 검증", "결론의 범위를 정확히 하기 위해");
card(s, 0.5, 1.45, 4.35, 3.5, "아직 확인하지 않은 것", "RL과 07시 예냉 스케줄의 EnergyPlus 재검증 (IDF 준비 완료, 실행 예정)\n\nRC는 재실 전 냉방 데이터 없이 맞춘 모델이라 예냉 효과를 과대·과소평가할 수 있음", { headColor: C.accent4 });
card(s, 5.15, 1.45, 4.35, 3.5, "가정과 한계", "RL 평가 날짜 = 학습 날짜 (별도 검증 기간 없음)\n\nPV ×20(교실 지붕 규모)은 가정 시나리오. 맑음 판정은 실측 PV, 기상은 TMYx라 원래 무관하지만, 이 25일은 우연히 맑은 날이 더 더웠음\n\n요금은 한전 공시가 아닌 강의 예제값(시간대 배치 가정). 전환 비용 300원, 불쾌 페널티 1,000원/°C·h도 가정값");
s.addNotes("한계를 분명히 하겠습니다. 가장 중요한 것은 아직 EnergyPlus 재검증을 하지 않았다는 점입니다. 학습된 스케줄은 IDF로 준비되어 있습니다. 또 RC 모델은 재실 전 냉방 데이터 없이 맞춘 모델이라 예냉 효과가 정확하지 않을 수 있습니다. RL 평가 날짜가 학습 날짜와 같고, PV 실측과 대표기상이 서로 다른 해의 자료라는 점, 비용 계수들이 가정값이라는 점도 한계입니다.");

// 14 --------------------------------------------------------------
s = content("결론", "참고문헌", "");
s.addText([
  { text: "Braun, J.E. (2003). Load control using building thermal mass. J. Solar Energy Engineering, 125, 292–301.", options: { breakLine: true } },
  { text: "Keeney, K. & Braun, J.E. (1997). Application of building precooling to reduce peak cooling requirements. ASHRAE Transactions, 103, 463–469.", options: { breakLine: true } },
  { text: "May-Ostendorp, P., Henze, G.P., et al. (2011). Model-predictive control of mixed-mode buildings with rule extraction. Building and Environment, 46(2), 428–437.", options: { breakLine: true } },
  { text: "Domahidi, A., Ullmann, F., Morari, M. & Jones, C.N. (2014). Learning decision rules for energy efficient building control. J. Process Control.", options: { breakLine: true } },
  { text: "Wang, Z. & Hong, T. (2020). Reinforcement learning for building controls: The opportunities and challenges. Applied Energy, 269, 115036.", options: { breakLine: true } },
  { text: "Arroyo, J., Manna, C., Spiessens, F. & Helsen, L. (2022). Reinforced model predictive control (RL-MPC) for building energy management. Applied Energy, 309, 118346.", options: { breakLine: true } },
  { text: "Kim, S.-I., Oh, J.-H. & Kim, E.-J. (2025). Set-point temperature representation in a resistance–capacitance network model. Applied Thermal Engineering, 278, 127228.", options: { breakLine: true } },
  { text: "Gao, et al. (2024). Study on the energy consumption characteristics and the self-sufficiency rate of rooftop photovoltaic of university campus buildings. Energies, 17(14), 3535.", options: { breakLine: true } },
  { text: "Luthander, R., Widén, J., Nilsson, D. & Palm, J. (2015). Photovoltaic self-consumption in buildings: A review. Applied Energy, 142, 80–94.", options: { breakLine: true } },
  { text: "Salom, J., Marszal, A.J., Widén, J., Candanedo, J. & Lindberg, K.B. (2014). Analysis of load match and grid interaction indicators in net zero energy buildings with simulated and monitored data. Applied Energy, 136, 119–131.", options: { breakLine: true } },
  { text: "Sutton, R.S. & Barto, A.G. (2018). Reinforcement Learning: An Introduction, 2nd ed." },
], { x: 0.5, y: 1.0, w: 9.0, h: 4.1, fontSize: 10, color: C.text1, isTextBox: true, margin: 0, valign: "top", paraSpaceAfter: 4 });

(async () => {
  await pres.writeFile({ fileName: "precool_rl_v2.pptx" });
  await applyTheme("precool_rl_v2.pptx", THEME);
  console.log("done");
})();
