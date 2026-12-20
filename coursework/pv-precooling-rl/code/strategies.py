"""제어 전략 = 15분 간격 '냉방 설정온도' 시계열 (1년치 35,040행 CSV). 이것이 E+의 입력이다.

CSV 열: cool_sp(°C) , occ(재실률)        (E+ Schedule:File 이 1열/2열을 읽는다)
 - 냉방을 끄고 싶은 시간은 설정온도를 40 °C 로 둔다 (실내가 40 °C 넘을 일은 없으므로 사실상 OFF).

전략
  S0 baseline   : 재실시간(평일 09~18시)에만 26 °C 로 냉방. 아침에 켜면 열이 쌓인 건물을 한 번에 식히느라 피크가 생긴다.
  S1 pre-cool   : 재실 2시간 전(07~09시)부터 24 °C 로 미리 식힌다 (PV 정보 안 씀).
  S2 fixed-shift: 매일 같은 시각에 11~14시 24 °C(예냉) + 15~18시 27 °C(완화). PV 정보 안 씀, 시각만 고정.
  S3 pv-aware   : S2 와 같은 동작이지만 'PV 가 풍부한 시각'을 발전량(일사)에서 골라 창을 정한다.
                   흐린 날은 PV 가 적으므로 S0 처럼 그냥 둔다.
  -> S2 vs S3 = PV 정보의 순수 효과,  S1/S2 vs S0 = '그냥 예냉한 효과'
"""
import numpy as np, pandas as pd

OFF, SP_NORMAL, SP_PRE, SP_RELAX = 40.0, 26.0, 24.0, 27.0
OCC_START, OCC_END = 9, 18
PR = 0.8                      # PV 성능비 (효율·손실 합친 값)

def read_epw(path):
    w = pd.read_csv(path, skiprows=8, header=None)
    # EPW 열: 1월 2일 3시(1~24, hour ending) / 6 건구온도 / 13 GHI [Wh/m2]
    return pd.DataFrame({"month": w[1], "day": w[2], "hour": w[3] - 1, "tdb": w[6], "ghi": w[13]})

def year_frame(epw, year=2026):
    idx = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:45", freq="15min")
    df = pd.DataFrame(index=idx)
    key = pd.MultiIndex.from_arrays([idx.month, idx.day, idx.hour])
    e = epw.set_index(["month", "day", "hour"])
    e = e[~e.index.duplicated()]
    df["ghi"] = e["ghi"].reindex(key).to_numpy()
    df["tdb"] = e["tdb"].reindex(key).to_numpy()
    df["ghi"] = df["ghi"].fillna(0.0)
    df["tdb"] = df["tdb"].ffill().bfill()
    df["hour"] = idx.hour + idx.minute / 60
    df["weekday"] = idx.weekday < 5
    df["occ"] = (df.weekday & (df.hour >= OCC_START) & (df.hour < OCC_END)).astype(float)
    df["pv_frac"] = (df.ghi / 1000 * PR).clip(0, 1)      # PV 출력 / 정격용량 (kW/kWp)
    return df

def setpoint(df, name):
    sp = pd.Series(OFF, index=df.index)
    occ, h = df.occ > 0, df.hour
    sp[occ] = SP_NORMAL                                           # 공통: 재실 중 26 °C
    if name == "S0":
        return sp
    if name == "S1":
        sp[df.weekday & (h >= OCC_START - 2) & (h < OCC_START)] = SP_PRE
        return sp
    if name == "S2":
        sp[df.weekday & (h >= 11) & (h < 14)] = SP_PRE
        sp[df.weekday & (h >= 15) & (h < OCC_END)] = SP_RELAX
        return sp
    if name == "S3":
        day = df.index.normalize()
        for d, g in df[df.weekday].groupby(day[df.weekday]):
            clear = g.pv_frac.sum() / 4 >= 3.0                    # 그날 PV 가 정격 3시간 이상 (맑은 날) 이면 이동
            if not clear:
                continue
            rich = g.index[(g.pv_frac >= 0.6) & (g.occ > 0)]       # PV 풍부한 재실 시각 -> 예냉
            late = g.index[(g.pv_frac < 0.4) & (g.hour >= 14) & (g.occ > 0)]   # PV 줄어드는 오후 -> 완화
            sp[rich] = SP_PRE
            sp[late] = SP_RELAX
        return sp
    raise ValueError(name)

CASES = ["S0", "S1", "S2", "S3"]

def write_case(epw_path, out_dir, name):
    import os
    df = year_frame(read_epw(epw_path))
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame({"cool_sp": setpoint(df, name).round(2), "occ": df.occ}).to_csv(
        os.path.join(out_dir, "inputs.csv"), index=False)
    return df
