"""결과 분석: 케이스별 수전 피크 / 냉방 전력량 / 쾌적 위반 / PV 자가소비.
사용: python analyze.py <서울.epw> [PV용량kWp=3]
순부하 = 냉방전력 + 조명/기기 전력 - PV발전 ,  수전 = max(순부하, 0)
냉방전력 = 냉방열량 / COP(외기),  COP = 3.5 - 0.08*(Tout-27) (2~5로 제한)  <- 가정. 바꿔서 민감도를 보자.
"""
import sys, re
from pathlib import Path
import numpy as np, pandas as pd
import strategies as S

def load_case(d):
    r = pd.read_csv(Path(d) / "eplusout.csv")
    t = r["Date/Time"].str.strip().str.extract(r"(\d+)/(\d+)\s+(\d+):(\d+):(\d+)").astype(int)
    h = t[2] % 24 + t[3] / 60                                # 24:00 -> 0:00 처리
    day = pd.to_datetime(dict(year=2026, month=t[0], day=t[1])) + pd.to_timedelta(t[2] // 24, unit="D")
    r.index = day + pd.to_timedelta(t[2] % 24, unit="h") + pd.to_timedelta(t[3], unit="min")
    col = lambda key: r[[c for c in r.columns if key in c][0]]
    return pd.DataFrame({"tz": col("Zone Mean Air Temperature"), "top": col("Zone Operative Temperature"),
                         "qcool": col("Total Cooling Rate"), "tout": col("Outdoor Air Drybulb"),
                         "other": col("Lights Electricity") + col("Equipment Electricity")})

def metrics(epw, kwp=3.0, cases=S.CASES, limit=27.0):
    fy = S.year_frame(S.read_epw(epw))
    rows, series = [], {}
    for c in cases:
        r = load_case(Path("cases") / c)
        pv = fy["pv_frac"].reindex(r.index) * kwp * 1000                          # W
        cop = (3.5 - 0.08 * (r.tout - 27)).clip(2, 5)
        r["pcool"] = r.qcool / cop
        r["net"] = r.pcool + r.other - pv
        r["imp"] = r.net.clip(lower=0)
        r["pv"] = pv
        occ = fy["occ"].reindex(r.index) > 0
        r["viol"] = ((r.top - limit).clip(lower=0) * occ) * 0.25                   # °C·h
        series[c] = r
        for d, g in r.groupby(r.index.normalize()):
            if fy.loc[g.index[0], "weekday"]:
                rows.append(dict(case=c, day=d, peak_kw=g.imp.max() / 1e3, cool_kwh=g.pcool.sum() * .25 / 1e3,
                                 import_kwh=g.imp.sum() * .25 / 1e3, pv_kwh=g.pv.sum() * .25 / 1e3,
                                 viol=g.viol.sum(), ghi=fy.loc[g.index, "ghi"].sum()))
    return pd.DataFrame(rows), series

if __name__ == "__main__":
    epw = sys.argv[1]; kwp = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
    df, series = metrics(epw, kwp)
    df["sky"] = np.where(df.ghi / df.groupby("case").ghi.transform("max") >= .6, "clear", "cloudy")
    pd.set_option("display.width", 200)
    for sky, g in [("전체", df)] + list(df.groupby("sky")):
        print(f"\n=== {sky} (평일 평균, PV {kwp} kWp) ===")
        print(g.groupby("case")[["peak_kw", "cool_kwh", "import_kwh", "viol"]].mean().round(2))
    df.to_csv("results_daily.csv", index=False)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        day = df[df.sky == "clear"].groupby("day").ghi.first().idxmax()
        fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
        for c, r in series.items():
            g = r[r.index.normalize() == day]; x = g.index.hour + g.index.minute / 60
            ax[0].plot(x, g.top, label=c); ax[1].plot(x, g.imp / 1e3, label=c); ax[2].plot(x, g.pcool / 1e3, label=c)
        ax[0].axhline(27, ls="--", c="r"); ax[0].set_ylabel("Operative T [°C]"); ax[1].set_ylabel("Grid import [kW]")
        ax[2].set_ylabel("Cooling elec [kW]"); ax[2].set_xlabel("hour"); ax[0].legend(); ax[0].set_title(str(day.date()))
        fig.tight_layout(); fig.savefig("clear_day.png", dpi=150); print("saved clear_day.png")
    except Exception as e:
        print("그림 생략:", e)
