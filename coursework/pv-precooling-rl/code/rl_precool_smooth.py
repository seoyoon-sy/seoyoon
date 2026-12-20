"""Q-learning 예냉 에이전트 (11주차 RL1 사례를 이 과제의 교실로 옮긴 것).

환경  : GPT가 EnergyPlus 결과에 맞춘 2상태(공기·구조체) RC 근사모델 (rc-model/model.json), 15분 스텝
        - 원래 식은 '재실 중'에만 냉방이 되게 되어 있어 재실 전 예냉을 못 표현한다.
          -> 냉방 가능 여부를 '행동'이 정하도록 바꿨다 (식 자체·계수는 그대로).
상태  : 시각(06~18시, 15분) x 실온 구간(0.5 °C) x 구조체 온도 구간(0.5 °C) x 그날 PV(맑음/흐림)
        강의 31장 실패 ② '구조체 온도를 못 봤다' -> 상태에 넣음
행동  : 냉방 설정온도 {끔, 24.5, 25.5, 26.0}
보상  : -(수전 전력량 x 시간대 요금) - 재실 중 27 °C 초과 페널티
        수전 = max(0, 냉방전력 + 조명·기기 - PV),  냉방전력 = 현열/0.75(SHR)/3.0(COP)  (GPT IDF 와 같은 가정)
학습  : 35일 기상을 이어 붙여 '끝나지 않는 과제'로 학습(γ=0.995) -> 실패 ① '하루만 보고 배웠다' 방지
        에피소드 시작 날짜·초기 온도 무작위 -> 실패 ③ '가 본 적 없는 상태' 완화
"""
import json, random, math, csv, sys
from pathlib import Path

BASE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("gpt/coursework/pv-precooling-rc")
PV_SCALE = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0     # GPT 배율(0.00483553)에 곱하는 배수
EPISODES = int(sys.argv[3]) if len(sys.argv) > 3 else 40000
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 1

P = json.load(open(BASE / "rc-model/model.json"))["parameters"]
ROWS = json.load(open(BASE / "rc-model/training.json"))[0]      # [외기, 일사, 습도, 재실, 설정, 실온, 냉방]
N = len(ROWS); DAYS = N // 96                                    # 35일, 07-06(월) 00:00 시작

# ---------- PV: 제2공학관 실측(시간별) x GPT 배율 x PV_SCALE ----------
pv = [0.0] * N
with open(BASE / "data/engineering-building-hourly.csv", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        ts = r["구간 시작 시각"]; m, d, h = int(ts[5:7]), int(ts[8:10]), int(ts[11:13])
        day = (m - 7) * 31 + d - 6                                # 07-06 -> 0
        kw = float(r["태양광 3대 발전량 합 (kWh)"]) * 0.00483553 * PV_SCALE
        for q in range(4):
            pv[day * 96 + h * 4 + q] = kw
daily_pv = [sum(pv[d * 96:(d + 1) * 96]) for d in range(DAYS)]
wd = [d for d in range(DAYS) if any(ROWS[d * 96 + k][3] for k in range(96))]
med = sorted(daily_pv[d] for d in wd)[len(wd) // 2]
SUNNY = [1 if daily_pv[d] >= med else 0 for d in range(DAYS)]

def price(k):                       # 강의 30장 요금(원/kWh)을 하계 시간대에 배치 (가정)
    h = (k % 96) / 4
    if h < 8 or h >= 22: return 100
    if 11 <= h < 12 or 13 <= h < 17: return 240
    return 160

ACTIONS = [None, 24.5, 25.5, 26.0]
W_COMFORT = 1000.0                  # 원 / (°C·h), 27 °C 초과 재실 페널티 (가정)
T_HI = 27.0
LIGHT_EQUIP = 0.768                 # kW, 재실 중 (GPT IDF: 48 m2 x 16 W/m2)

def step(k, air, mass, sp):
    """RC 한 스텝. sp=None 이면 냉방 끔. 반환: 다음 실온, 다음 구조체, 현열냉방 kW"""
    o, sun, hum, occ = ROWS[k][0], ROWS[k][1], ROWS[k][2], ROWS[k][3]
    free = air + (P["outdoorAirGain"] + P["occupiedExtraOutdoorGain"] * occ) * (o - air) \
         + P["massAirGain"] * (mass - air) + P["solarAirGain"] * sun + P["occupiedInternalGain"] * occ
    cap = max(0.0, min(6.5, P["sensibleCapReference"] - P["capOutdoorSensitivity"] * max(0.0, o - air)
                       - P["capHumiditySensitivity"] * (hum - 14)))
    q = 0.0 if sp is None else max(0.0, min(cap, (free - sp) * P["controllerResponse"] / P["coolingTempGain"]))
    new_air = free - P["coolingTempGain"] * q
    new_mass = mass + P["outdoorMassGain"] * (o - mass) + P["airMassGain"] * (air - mass) \
               + P["solarMassGain"] * sun
    return new_air, new_mass, q

def reward(k, air_next, q):
    occ = ROWS[k][3]
    elec = q / 0.75 / 3.0 + LIGHT_EQUIP * occ
    imp = max(0.0, elec - pv[k])
    cost = price(k) * imp * 0.25
    pen = W_COMFORT * max(0.0, air_next - T_HI) * 0.25 if occ else 0.0
    return -(cost + pen), imp, elec, cost, pen

# ---------- 이산화 ----------
T0, NB = 22.0, 24                   # 22~34 °C, 0.5 °C 간격
def b(t): return min(NB - 1, max(0, int((t - T0) / 0.5)))
HOLD = 4                            # 4스텝(1시간)마다 결정, 그 사이는 같은 설정 유지
SWITCH_PEN = 300.0                  # 원/회, 설정을 바꿀 때마다 (끔<->켬, 온도 변경 모두)
def decision(k):                    # 평일 06:00~18:00, 정시에만 결정
    h = k % 96
    return 24 <= h < 72 and h % HOLD == 0 and any(ROWS[(k // 96) * 96 + j][3] for j in range(96))
MB = 12                            # 구조체: 22~34 °C, 1 °C 간격 (느리게 변하므로 굵게)
def bm(t): return min(MB - 1, max(0, int(t - T0)))
def sidx(k, air, mass, prev_a=0):
    return (((((k % 96) - 24) // HOLD * NB + b(air)) * MB + bm(mass)) * 2 + SUNNY[k // 96]) * 4 + prev_a
NS = (48 // HOLD) * NB * MB * 2 * 4
Q = [[0.0] * len(ACTIONS) for _ in range(NS)]
VISIT = [0] * NS
NSA = [[0] * len(ACTIONS) for _ in range(NS)]   # (상태,행동) 방문 횟수 -> 학습률 1/n^0.7

GAMMA, ALPHA = 0.995, 0.1
def act(s, eps):
    if random.random() < eps: return random.randrange(len(ACTIONS))
    row = Q[s]; m = max(row); return random.choice([a for a in range(len(ACTIONS)) if row[a] == m])

def window(k):                      # 평일 06~18시 = 에이전트가 운전하는 구간
    h = k % 96
    return 24 <= h < 72 and any(ROWS[(k // 96) * 96 + j][3] for j in range(96))

def train(episodes):
    random.seed(SEED)
    for ep in range(episodes):
        eps = max(0.05, 1.0 - ep / (0.7 * episodes))
        d = random.choice(wd); k = d * 96
        air = 24 + random.random() * 6; mass = air + random.uniform(-1.5, 1.5)
        prev = None; cur = 0                                    # cur = 지금 유지 중인 행동 (0 = 끔)
        end = k + 96 * 3
        while k < min(end, N):
            sw = 0.0
            if decision(k):
                s = sidx(k, air, mass, cur); a = act(s, eps)
                if prev:
                    ps, pa, G, g = prev
                    NSA[ps][pa] += 1
                    Q[ps][pa] += (1 / NSA[ps][pa] ** 0.7) * (G + g * max(Q[s]) - Q[ps][pa])
                sw = SWITCH_PEN if a != cur else 0.0
                cur = a; prev = (s, a, 0.0, 1.0); VISIT[s] += 1
            elif not window(k):
                cur = 0
            air2, mass2, q = step(k, air, mass, ACTIONS[cur])
            r = reward(k, air2, q)[0] - sw
            if prev:
                ps, pa, G, g = prev; prev = (ps, pa, G + g * r, g * GAMMA)
            air, mass, k = air2, mass2, k + 1

def policy_rule(name):
    def f(k, air, mass, cur):
        h = (k % 96) / 4
        if name == "S0_baseline":     return 26.0 if 9 <= h < 18 else None
        if name == "S1_precool0700":  return 24.5 if 7 <= h < 9 else (26.0 if 9 <= h < 18 else None)
        if name == "S2_gpt1113":      return 24.5 if 11 <= h < 13 else (26.0 if 9 <= h < 18 else None)
        if name.startswith("RL"):
            if decision(k):
                return ACTIONS[max(range(len(ACTIONS)), key=lambda a: Q[sidx(k, air, mass, ACTIONS.index(cur))][a])]
            return cur if window(k) else None
    return f

WDSET = set(wd)
def evaluate(name):
    pol = policy_rule(name)
    air = ROWS[0][5]; mass = air + P["initialMassOffset"]
    days = {}; trace = []; cur = None
    for k in range(N):
        sp = pol(k, air, mass, cur) if (k // 96) in WDSET else None   # 주말은 모든 운전이 냉방 끔
        air2, mass2, q = step(k, air, mass, sp)
        r, imp, elec, cost, pen = reward(k, air2, q)
        d = k // 96
        if d in wd:
            D = days.setdefault(d, dict(cost=0, imp=0, elec=0, peak=0, viol=0, cool_kwh=0, switches=0))
            D["cost"] += cost; D["imp"] += imp * .25; D["elec"] += elec * .25; D["peak"] = max(D["peak"], imp)
            D["viol"] += max(0, air2 - T_HI) * .25 * ROWS[k][3]; D["cool_kwh"] += q / .75 / 3 * .25
            D["switches"] += (sp != cur)
        trace.append((k, sp if sp is not None else "", round(air2, 3), round(mass2, 3), round(q, 3), round(pv[k], 3)))
        air, mass, cur = air2, mass2, sp
    n = len(days); tot = {x: sum(D[x] for D in days.values()) for x in ["cost", "imp", "elec", "viol", "cool_kwh", "switches"]}
    return dict(case=name, cost_per_day=tot["cost"] / n, import_kwh_24d=tot["imp"], cool_elec_kwh_24d=tot["cool_kwh"],
                peak15_kw=max(D["peak"] for D in days.values()), viol_Ch_24d=tot["viol"],
                switches_per_day=tot["switches"] / n), trace

if __name__ == "__main__":
    train(EPISODES)
    out = Path(f"rl_out_smooth/pv{PV_SCALE:g}_seed{SEED}"); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in ["S0_baseline", "S1_precool0700", "S2_gpt1113", "RL_smooth"]:
        m, tr = evaluate(name); rows.append(m)
        with open(out / f"trace_{name}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["step", "setpoint", "air", "mass", "q_kWth", "pv_kW"]); w.writerows(tr)
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    seen = sum(1 for v in VISIT if v); print(f"PV x{PV_SCALE:g}, seed {SEED}, episodes {EPISODES}, visited states {seen}/{NS}")
    for r in rows: print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    json.dump(Q, open(out / "Q.json", "w"))
