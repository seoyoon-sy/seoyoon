"""전체 기간에서 ISO 9869-1 평균법 창별 U 와 수렴 조건 (교수님 회의 방향: 창마다 U 가 얼마나 달라지는지 먼저 확인).
U = Σq / Σ(Ti - To)  (공기 대 공기, 지금까지의 ISO U 와 같은 정의)
창 길이 D = 5, 7 일, 시작 시각 하루 간격. 창마다 ISO 9869-1 (2014) 7.2.1 의 조건:
  (a) 기간 72 h 이상, 24 h 배수                -> 5, 7 일 창은 항상 만족
  (b) 끝의 U 가 24 h 전 U 와 ±5 % 이내         (창 시작부터 누적한 U)
  (c) 처음 INT(2D/3) 일과 마지막 INT(2D/3) 일의 U 차이 ±5 % 이내
  (d) 축열 변화가 통과 열량의 5 % 미만        -> 표면온도를 쓰지 않으므로 평가하지 않음
보간: calibrate_cap.despike 와 같은 짧은 튐 보간을 쓴다. 501 의 Ti 채운 구간이 겹치는 비율도 기록.
실행: python src/iso_windows.py   결과: results/iso_windows/"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from field_data import load
from calibrate_cap import despike

OUT = Path(__file__).resolve().parents[1] / "results/iso_windows"; OUT.mkdir(parents=True, exist_ok=True)
UNITS = ["501", "606", "607"]
WINS = [5, 7]
STEP = 1440                                  # 창 시작은 하루 간격


def full(unit):
    d = load(f"{unit}호", "2022-12-21", None)
    d, _ = despike(d)
    return d


def windows(d, D):
    q, dT, f = d.q.values, (d.Ti - d.To).values, d.ti_filled.values
    cq, cT = np.r_[0, np.cumsum(q)], np.r_[0, np.cumsum(dT)]
    U = lambda a, b: (cq[b] - cq[a]) / (cT[b] - cT[a])
    nw, n = D * 1440, len(q); k = int(2 * D / 3) * 1440; rows = []
    for s in range(0, n - nw + 1, STEP):
        e = s + nw; u = U(s, e); u24 = U(s, e - 1440); uf, ul = U(s, s + k), U(e - k, e)
        rows.append(dict(start=d.index[s], end=d.index[e - 1], U=u, crit_b=abs(u - u24) / u * 100,
                         crit_c=abs(uf - ul) / u * 100, filled_pct=100 * f[s:e].mean(), dT_mean=dT[s:e].mean()))
    r = pd.DataFrame(rows); r["converged"] = (r.crit_b <= 5) & (r.crit_c <= 5)
    return r


if __name__ == "__main__":
    S, allr = [], []
    for u in UNITS:
        d = full(u)
        for D in WINS:
            r = windows(d, D); r.insert(0, "days", D); r.insert(0, "unit", u); allr.append(r)
            r.to_csv(OUT / f"{u}_{D}d.csv", index=False)
            c = r[r.converged]
            S.append(dict(unit=u, days=D, period=f"{d.index[0]:%m-%d} ~ {d.index[-1]:%m-%d %H:%M}", n_win=len(r),
                          n_conv=len(c), U_min=r.U.min(), U_max=r.U.max(), U_mean=r.U.mean(), cv_pct=100 * r.U.std() / r.U.mean(),
                          conv_U_min=c.U.min() if len(c) else np.nan, conv_U_max=c.U.max() if len(c) else np.nan,
                          conv_cv_pct=100 * c.U.std() / c.U.mean() if len(c) > 1 else np.nan))
    S = pd.DataFrame(S); S.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 220); print(S.round(4).to_string(index=False))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.dates as mdates
    R = pd.concat(allr)
    fig, axs = plt.subplots(len(UNITS), 1, figsize=(10, 3 * len(UNITS)), sharex=True)
    for ax, u in zip(axs, UNITS):
        for D, col in zip(WINS, ["#1f77b4", "#d62728"]):
            g = R[(R.unit == u) & (R.days == D)]
            ax.plot(g.start, g.U, "-", color=col, lw=1.2, marker="s", mfc="none", ms=5, label=f"{D}-day window")
            gc = g[g.converged]; ax.plot(gc.start, gc.U, "o", color=col, ms=2.5, label=f"{D}-day, ISO criteria (b)(c) met")
            gf = g[g.filled_pct > 0]
            if len(gf): ax.plot(gf.start, gf.U, "x", color="#888888", ms=3, label="overlaps 501 filled Ti" if D == WINS[0] else None)
        ax.set_ylabel(f"{u}\nU_ISO, W/(m²K)"); ax.grid(alpha=.3)
    axs[0].legend(frameon=False, fontsize=8, ncol=3)
    axs[-1].set_xlabel("window start"); axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    fig.suptitle("ISO 9869-1 average method over the full period: U per window (start every day)")
    fig.tight_layout(); fig.savefig(OUT / "fig_iso_windows.png", dpi=150)
