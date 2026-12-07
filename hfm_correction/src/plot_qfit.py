"""실측 열류와 모델 열류를 전체 기간에 겹쳐 그린다 (지금 쓰는 데이터: 원본 파일 + 튐 보간).
모델은 calibrate_full 의 'none'(보정 없음) 1단계 값: 그 λ 에서 초기 모드 2개만 맞춤.
실행: python src/plot_qfit.py [세대 ...]    결과: results/full/fig_q_fit_<세대>.png"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
import calibrate_full as cf
from calibrate_cap import layers
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.dates as mdates


def one(unit):
    d, mask = cf.data(unit); Ti, To, qm = d.Ti.values, d.To.values, d.q.values; z = np.zeros(len(Ti))
    lam = float(pd.read_csv(cf.OUT / f"{unit}_stage1.csv").set_index("variant").loc["none", "lam"])
    L = layers(1.0, lam); b = w.simulate(L, Ti, To); hi, ho = b["hi_tot"].mean(), b["ho_tot"].mean()
    tau, V = w.modes(L, hi, ho); hrb = b["hri"].mean() / 0.9
    M = np.column_stack([w.simulate(L, z, z, rad="linear", hrb=hrb, T_init=V[:, j])["q_in"] for j in (0, 1)])
    a = np.linalg.lstsq(M[mask], (qm - b["q_in"])[mask], rcond=None)[0]; qmod = b["q_in"] + M @ a
    rmse = np.sqrt(np.mean((qmod - qm)[mask] ** 2))
    fig, ax = plt.subplots(figsize=(13, 3.8))
    ax.plot(d.index, qm, color="#888888", lw=0.6, label="measured q (HFM, raw file, spikes interpolated)")
    ax.plot(d.index, qmod, color="#d62728", lw=1.0, label=f"model, λ {lam:.4f}, U {w.u_value(L, hi, ho):.3f}, RMSE {rmse:.3f}")
    ax.set_ylabel("q, W/m²"); ax.grid(alpha=.3); ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d")); ax.set_title(f"{unit}, full period", fontsize=10)
    fig.tight_layout(); fig.savefig(cf.OUT / f"fig_q_fit_{unit}.png", dpi=150)


if __name__ == "__main__":
    for u in sys.argv[1:] or ["606"]:
        one(u)
