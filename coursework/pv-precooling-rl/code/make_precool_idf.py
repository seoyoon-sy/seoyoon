"""GPT의 01_baseline.idf 에서 '진짜 예냉'(재실 전 냉방) 케이스를 만든다.
바꾸는 것은 딱 세 군데:
  1) 냉방 설정온도: 상수 26 -> 평일 [시작시각~09시] 예냉온도, 이후 26
  2) 냉방 가능 스케줄을 재실 스케줄에서 분리 (사람/조명/환기는 그대로 09~18시)
  3) (선택) 냉방 용량 한도 해제: LimitCapacity -> NoLimit
"""
import sys, re
from pathlib import Path
src, outdir = Path(sys.argv[1]), Path(sys.argv[2])
base = src.read_text(encoding="utf-8", errors="strict")
NL = "\r\n" if "\r\n" in base else "\n"

OLD_SP = NL.join(["Schedule:Constant,", "  Cooling Setpoint,", "  Temperature,", "  26.0;"])
OLD_AV = NL.join(["  6500,", "  Always Off,", "  Occupied and Cooling Available,"])
OLD_LIM = NL.join(["  NoLimit,", "  ,", "  ,", "  LimitCapacity,"])
for s in (OLD_SP, OLD_AV, OLD_LIM):
    assert base.count(s) == 1, s

def hm(h):  # 7.5 -> "07:30"
    return f"{int(h):02d}:{int(round((h % 1) * 60)):02d}"

def make(start, t_pre, unlimited):
    sp = [f"Schedule:Compact,", "  Cooling Setpoint,", "  Temperature,", "  Through: 12/31,", "  For: Weekdays,",
          f"  Until: {hm(start)},", "  26.0,", "  Until: 09:00,", f"  {t_pre},", "  Until: 24:00,", "  26.0,",
          "  For: AllOtherDays,", "  Until: 24:00,", "  26.0;", "",
          "Schedule:Compact,", "  Cooling Available,", "  Fraction,", "  Through: 12/31,", "  For: Weekdays,",
          f"  Until: {hm(start)},", "  0,", "  Until: 18:00,", "  1,", "  Until: 24:00,", "  0,",
          "  For: AllOtherDays,", "  Until: 24:00,", "  0;"]
    t = base.replace(OLD_SP, NL.join(sp))
    t = t.replace(OLD_AV, NL.join(["  6500,", "  Always Off,", "  Cooling Available,"]))
    if unlimited:
        t = t.replace(OLD_LIM, NL.join(["  NoLimit,", "  ,", "  ,", "  NoLimit,"]))
    return t

cases = []
for unl in (True, False):
    tag = "unlimited" if unl else "limited6500"
    if unl:  # 비교 기준: 용량 해제 일반 냉방 (GPT 01 과 같은데 한도만 해제)
        t = base.replace(OLD_LIM, NL.join(["  NoLimit,", "  ,", "  ,", "  NoLimit,"]))
        cases.append((f"01u_baseline_{tag}.idf", t))
    for start, tp in [(7, 24.5), (7, 25.5), (8, 24.5)]:
        cases.append((f"05_precool_{hm(start).replace(':','')}_{tp}_{tag}.idf", make(start, tp, unl)))
outdir.mkdir(parents=True, exist_ok=True)
for name, t in cases:
    (outdir / name).write_bytes(t.encode("utf-8"))
    print(name)
