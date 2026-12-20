"""RL(또는 아무 정책)의 15분 설정온도 기록(trace csv) -> EnergyPlus IDF.
RC 모델에서 정한 날짜·시각별 설정온도를 그대로 EnergyPlus(가상 실건물)에 재생해 성능이 유지되는지 본다.
 - 설정온도 칸이 비어 있으면 냉방 끔 -> 'Cooling Available' 0
 - 바꾸는 곳은 make_precool_idf.py 와 같은 세 군데(설정온도, 냉방 가능, 선택: 용량 한도)
사용: python rl_to_idf.py <01_baseline.idf> <trace.csv> <out.idf> [unlimited]
"""
import sys, csv, datetime as dt
from pathlib import Path

src, trace, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
unlimited = len(sys.argv) > 4 and sys.argv[4] == "unlimited"
base = src.read_text(encoding="utf-8"); NL = "\r\n" if "\r\n" in base else "\n"
OLD_SP = NL.join(["Schedule:Constant,", "  Cooling Setpoint,", "  Temperature,", "  26.0;"])
OLD_AV = NL.join(["  6500,", "  Always Off,", "  Occupied and Cooling Available,"])
OLD_LIM = NL.join(["  NoLimit,", "  ,", "  ,", "  LimitCapacity,"])
for s in (OLD_SP, OLD_AV, OLD_LIM): assert base.count(s) == 1

day0 = dt.date(2026, 7, 6)
days = {}
for r in csv.DictReader(open(trace)):
    k = int(r["step"]); d, slot = divmod(k, 96)
    days.setdefault(d, [None] * 96)[slot] = float(r["setpoint"]) if r["setpoint"] != "" else None

def hm(slot): m = (slot + 1) * 15; return f"{m // 60:02d}:{m % 60:02d}"

def compact(name, kind, value_fn, default):
    L = ["Schedule:Compact,", f"  {name},", f"  {kind},"]
    first = day0 - dt.timedelta(days=1)
    L += [f"  Through: {first.month:02d}/{first.day:02d},", "  For: AllDays,", "  Until: 24:00,", f"  {default},"]
    for d in sorted(days):
        date = day0 + dt.timedelta(days=d); vals = [value_fn(v) for v in days[d]]
        L += [f"  Through: {date.month:02d}/{date.day:02d},", "  For: AllDays,"]
        for i, v in enumerate(vals):                       # 값이 바뀌는 곳에서만 Until 을 쓴다
            if i == 95 or vals[i + 1] != v:
                L += [f"  Until: {hm(i)},", f"  {v},"]
    L += ["  Through: 12/31,", "  For: AllDays,", "  Until: 24:00,", f"  {default};"]
    return NL.join(L)

sp = compact("Cooling Setpoint", "Temperature", lambda v: 26.0 if v is None else v, 26.0)
av = compact("Cooling Available", "Fraction", lambda v: 0 if v is None else 1, 0)
t = base.replace(OLD_SP, sp + NL + NL + av)
t = t.replace(OLD_AV, NL.join(["  6500,", "  Always Off,", "  Cooling Available,"]))
if unlimited: t = t.replace(OLD_LIM, NL.join(["  NoLimit,", "  ,", "  ,", "  NoLimit,"]))
out.write_bytes(t.encode("utf-8"))
print("wrote", out, "days", len(days))
