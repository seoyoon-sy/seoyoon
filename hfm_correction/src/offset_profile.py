"""온도 오프셋 δ 를 넓은 범위(±2 ℃)로 두면 정해지는지 확인.
δ 를 고정값으로 바꿔 가며, 그때마다 λ 와 초기 모드를 최적으로 맞춘 7일 q RMSE 와 U 를 기록한다(프로파일).
결과: results/offset_profile/"""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.optimize import lsq_linear
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
from field_data import load

OUT = Path(__file__).resolve().parents[1] / "results/offset_profile"; OUT.mkdir(parents=True, exist_ok=True)
LAMS = np.linspace(0.03, 0.16, 40)
DELTAS = np.round(np.arange(-2.0, 2.01, 0.1), 2)


def run(unit):
    d = load(f"{unit}호", "2022-12-21", 7)
    Ti, To, qm = d.Ti.values, d.To.values, d.q.values; n = len(Ti)
    mask = (np.arange(n) >= 180) & ~d.ti_filled.values
    rows = []
    for lam in LAMS:
        L = w.with_lambda(w.WALL_309, lam)
        b = w.simulate(L, Ti, To); q0 = b["q_in"]
        phd = w.simulate(L, Ti + 1.0, To)["q_in"] - q0
        hi, ho = b["hi_tot"].mean(), b["ho_tot"].mean()
        tau, V = w.modes(L, hi, ho); z = np.zeros(n); hrb = b["hri"].mean() / 0.9
        ph = [w.simulate(L, z, z, rad="linear", hrb=hrb, T_init=V[:, j])["q_in"] for j in (0, 1)]
        A = np.column_stack([p[mask] for p in ph])
        U = w.u_value(L, hi, ho)
        for dl in DELTAS:
            y = (qm - q0 - dl * phd)[mask]
            s = lsq_linear(A, y)
            rows.append(dict(unit=unit, lam=lam, U=U, delta=dl, rmse=np.sqrt(np.mean((A @ s.x - y) ** 2))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    with Pool(4) as p:
        R = pd.concat(p.map(run, ["501", "606", "607", "1204"]), ignore_index=True)
    R.to_csv(OUT / "grid.csv", index=False)
    prof = R.loc[R.groupby(["unit", "delta"]).rmse.idxmin()].sort_values(["unit", "delta"])
    prof.to_csv(OUT / "profile.csv", index=False)
    for u, g in prof.groupby("unit", sort=False):
        b = g.loc[g.rmse.idxmin()]
        print(f"{u}: best δ {b.delta:+.1f}  U {b.U:.3f}  RMSE {b.rmse:.4f}")
        for dl in [-2, -1, -0.5, -0.3, 0, 0.3, 0.5, 1, 2]:
            r = g[np.isclose(g.delta, dl)].iloc[0]
            print(f"   δ {dl:+.1f}: U {r.U:.3f}  RMSE {r.rmse:.4f}  (+{100*(r.rmse/b.rmse-1):.2f} %)")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for u, g in prof.groupby("unit", sort=False):
        axs[0].plot(g.delta, g.rmse, label=u); axs[1].plot(g.delta, g.U, label=u)
    for ax in axs: ax.axvspan(-0.3, 0.3, color="#dddddd", lw=0); ax.grid(alpha=.3); ax.set_xlabel("temperature offset δ, K")
    axs[0].set_ylabel("best 7-day q RMSE, W/m²"); axs[1].set_ylabel("U at that δ, W/(m²K)"); axs[0].legend(frameon=False)
    fig.suptitle("Offset profile: for each fixed δ, λ and initial state refitted (grey = ±0.3 K sensor spec)")
    fig.tight_layout(); fig.savefig(OUT / "fig_offset_profile.png", dpi=150)
