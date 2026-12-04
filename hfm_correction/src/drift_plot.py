"""drift_study 결과 그림: 세대별 1일 구간 U, 기본 가정(열용량 x1.0)과 RMSE 최소 열용량."""
from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = Path(__file__).resolve().parents[1] / "results/drift"
S = pd.read_csv(D / "summary.csv"); R = pd.read_csv(D / "rolling_1d.csv")
fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
for ax, u in zip(axs.flat, [501, 606, 607, 1204]):
    s = S[(S.unit == u) & S.variant.str.match(r"^(base|cap_)")]
    best = s.loc[s.rmse.idxmin()]
    for v, c, lab in [("base", "#1f77b4", "heat capacity x1.0 (design)"), (best.variant, "#d62728", f"x{best.cap:g} (min RMSE)")]:
        r = R[(R.unit == u) & (R.variant == v)]
        ss = s[s.variant == v].iloc[0]
        ax.plot(r.t_mid_day, r.U, color=c, lw=1.6, label=f"{lab}: RMSE {ss.rmse:.2f}, CV {ss.cv1d:.1f} %")
    ax.set_title(f"{u}"); ax.grid(alpha=.3); ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_ylabel("1-day window U, W/(m²K)")
for ax in axs[-1]: ax.set_xlabel("window centre, days from 12/21 00:00")
fig.suptitle("Downward drift of dynamic U vs masonry heat capacity assumption")
fig.tight_layout(); fig.savefig(D / "fig_drift_capacity.png", dpi=150)
