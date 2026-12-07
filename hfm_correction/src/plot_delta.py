"""δ(t) 보정 결과 그림: 실측·모델 열류, δ(t), 맞춤에 쓰지 않은 실측 Tsi 로 구한 실내 표면계수.
실행: python src/plot_delta.py [매듭 시간] [α]    결과: results/delta/fig_delta_<세대>.png"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import calibrate_full as cf
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.dates as mdates
plt.rcParams["font.family"] = "WenQuanYi Zen Hei"; plt.rcParams["axes.unicode_minus"] = False
OUT = Path(__file__).resolve().parents[1] / "results/delta"


def one(u, knot, alpha):
    d, mask = cf.data(u); t = d.index; qm = d.q.values
    q, delta = np.load(OUT / f"{u}_series.npz")[f"{knot}_{alpha}"]
    S = pd.read_csv(OUT / "summary.csv"); r = S[(S.unit == int(u)) & (S.knot_h == knot) & (S.alpha == alpha)].iloc[0]
    dT = (d.Ti - d.Tsi).values
    hm = pd.Series(np.where(np.abs(dT) > 0.5, qm / np.where(dT == 0, np.nan, dT), np.nan), index=t).rolling(60, center=True, min_periods=15).median()
    sm = lambda y: pd.Series(y, index=t).rolling(60, center=True, min_periods=1).mean()
    fig, ax = plt.subplots(3, 1, figsize=(13, 9.5), sharex=True)
    ax[0].plot(t, sm(qm), color="#555", lw=1, label="실측 열류 (1시간 평균)")
    ax[0].plot(t, sm(q), color="#C4541F", lw=1, label=f"보정 후 모델: RMSE {r.rmse:.3f} (1시간 {r.rmse_1h:.3f}), U {r.U:.3f}")
    ax[0].set_ylabel("q, W/m²"); ax[0].set_title(f"{u}호: 실내 온도 보정 δ(t), 매듭 {knot}시간, 벌점 {alpha:g}", fontsize=11)
    ax[1].plot(t, np.where(mask, delta, np.nan), color="#2F64A8", lw=1, label=f"δ(t): 표준편차 {r.delta_std:.2f} K, 상수 오차 실내 {r.c_i:+.2f} K, 실외 {r.c_o:+.2f} K")
    ax[1].axhline(0, color="k", lw=.6); ax[1].set_ylabel("δ, K"); ax[1].set_title("실내 유효온도 보정량 (평균 0)", fontsize=11)
    ax[2].plot(t, hm.where(mask), color="#555", lw=1, label=f"실측 q / (Ti - Tsi) (맞춤에 안 씀), δ와 상관 {r.corr_hmeas:+.2f}")
    ax[2].set_ylim(4, 13); ax[2].set_ylabel("W/m²K"); ax[2].set_title("독립 확인: 실측 표면온도로 구한 실내 표면계수", fontsize=11)
    for a in ax:
        a.grid(alpha=.3); a.legend(frameon=False, fontsize=8.5, loc="upper right")
        if d.ti_filled.any():
            tt = t[d.ti_filled.values]; a.axvspan(tt[0], tt[-1], color="#F2C94C", alpha=.3, lw=0)
    ax[2].xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    fig.tight_layout(); fig.savefig(OUT / f"fig_delta_{u}.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    knot = int(sys.argv[1]) if len(sys.argv) > 1 else 1; alpha = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
    for u in ["606", "607", "501"]:
        one(u, knot, alpha)
