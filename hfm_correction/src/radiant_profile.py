"""복사온도 보정값을 넓은 범위(−3 ~ +3 K)에서 고정값으로 바꿔 가며, 창별 U 의 흔들림과 U 수준이 어떻게 변하는지 본다.
흔들림이 범위 안 어느 값에서 가장 작으면 데이터가 그 값을 고른 것, 범위 끝으로 계속 가면 정해지지 않는 것.
열용량은 calibrate_full 의 'cap' 결과값으로 고정. 실내·실외 복사온도를 각각 따로 바꿔 본다 (다른 쪽은 0).
실행: python src/radiant_profile.py   결과: results/radiant_profile/"""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
import calibrate_full as cf
from calibrate_cap import layers, parabola

OUT = Path(__file__).resolve().parents[1] / "results/radiant_profile"; OUT.mkdir(parents=True, exist_ok=True)
UNITS = ["606", "607", "501"]
VALS = np.round(np.arange(-3.0, 3.01, 0.5), 2)


def one(unit):
    s1 = pd.read_csv(cf.OUT / f"{unit}_stage1.csv").set_index("variant")
    cap = float(s1.loc["cap", "cap"])
    A, H = cf.task((unit, cap))
    d, mask = cf.data(unit); qm = d.q.values; n = len(qm)
    rows = []
    for which, col in (("Tri", 3), ("Tro", 4)):
        for v in VALS:
            # 고정한 복사온도 보정을 기본 응답에 더한 뒤, λ 격자마다 초기 모드만 맞춤
            Av = A.copy(); Av[:, 0] = A[:, 0] + v * A[:, col]
            rm, xs = [], []
            for k in range(len(cf.LAMS)):
                x, r = cf.fit(Av[k], qm, mask, []); rm.append(r); xs.append(x)
            lam, r, edge = parabola(cf.LAMS, np.array(rm)); k = int(np.argmin(rm)); x = xs[k]
            hi, ho = H[k]
            R = np.array([cf.model(Av[j], x) - qm for j in range(len(cf.LAMS))])
            for D in (5, 7):
                U = []
                for s in range(0, n - D * 1440 + 1, 1440):
                    sl = slice(s, s + D * 1440); m = mask[sl]
                    if m.mean() < 0.5: continue
                    lw, _, _ = parabola(cf.LAMS, (R[:, sl][:, m] ** 2).sum(1)); U.append(w.u_value(layers(cap, lw), hi, ho))
                U = np.array(U)
                rows.append(dict(unit=unit, which=which, value=v, days=D, cap=cap, lam_full=lam, lam_edge=edge, rmse=r,
                                 U_mean=U.mean(), range_pct=100 * (U.max() - U.min()) / U.mean(), cv_pct=100 * U.std() / U.mean()))
    return rows


if __name__ == "__main__":
    with Pool(3) as p:
        R = pd.DataFrame([r for rows in p.map(one, UNITS) for r in rows])
    R.to_csv(OUT / "profile.csv", index=False)
    pd.set_option("display.width", 200)
    print(R[R.days == 7].round(3).to_string(index=False))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 2, figsize=(11, 9), sharex=True)
    lab = dict(Tri="indoor radiant offset", Tro="outdoor radiant offset")
    for j, wch in enumerate(["Tri", "Tro"]):
        for u in UNITS:
            g = R[(R.unit == u) & (R.which == wch) & (R.days == 7)]
            axs[0, j].plot(g.value, g.range_pct, "o-", ms=3, label=u)
            axs[1, j].plot(g.value, g.U_mean, "o-", ms=3, label=u)
            axs[2, j].plot(g.value, g.rmse, "o-", ms=3, label=u)
        for ax in axs[:, j]: ax.axvline(0, color="#888888", ls="--", lw=1); ax.axvspan(-1, 1, color="#eeeeee", lw=0); ax.grid(alpha=.3)
        axs[0, j].set_title(lab[wch]); axs[2, j].set_xlabel(f"{lab[wch]}, K")
    axs[0, 0].set_ylabel("7-day window U spread\n(max−min)/mean, %"); axs[1, 0].set_ylabel("mean window U"); axs[2, 0].set_ylabel("full-period q RMSE")
    axs[0, 0].legend(frameon=False)
    fig.suptitle("Radiant temperature correction fixed at each value (grey = ±1 K range used before)")
    fig.tight_layout(); fig.savefig(OUT / "fig_radiant_profile.png", dpi=150)
