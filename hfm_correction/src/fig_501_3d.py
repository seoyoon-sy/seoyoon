"""501호 학습 3일: 남은 오차가 어디서 나오는지, 촘촘한 격자/다른 보정과 비교."""
import sys; sys.path.insert(0, "src")
import pickle, numpy as np, pandas as pd, final_compare as fc, explore_params as ep
OUT = fc.OUT; fc.prep(); matplotlib, plt = fc._plt()
P = pd.read_csv(OUT / "pred_501_train3.csv", index_col=0, parse_dates=True)
q_off = pickle.load(open(OUT / "tsi_offset.pkl", "rb"))[("501", 0, 24)][0]
P["off"] = np.where(ep.data("501")[5], q_off, np.nan)
fig, ax = plt.subplots(1, 2, figsize=(17, 5.2), gridspec_kw=dict(width_ratios=[1.6, 1]))
K = [("hfm", "보정 없는 기준", fc.COL["hfm"]), ("tr_shift", "λ + 복사온도 시간 이동", fc.COL["tr_shift"]), ("off", "+ 표면온도 실내온도 오프셋", "#c2185b")]
for k, (c, lab, col) in enumerate(K):
    r = (P[c] - P.meas).resample("1D").mean()
    ax[0].bar(np.arange(len(r)) + (k - 1) * .27, r.values, .25, color=col, label=lab)
ax[0].set_xticks(np.arange(len(r))); ax[0].set_xticklabels([f"{t:%m/%d}" for t in r.index], rotation=60, fontsize=8)
ax[0].axhline(0, c="k", lw=.7); ax[0].axvspan(-.5, 2.5, color="#257de0", alpha=.08, lw=0); ax[0].axvspan(6.5, len(r) - .5, color="#f47230", alpha=.07, lw=0)
ax[0].text(1, .75, "학습 3일", ha="center", color="#1757ac"); ax[0].text(9.5, .75, "검증 기간", ha="center", color="#b4501b")
ax[0].set_ylabel("일평균 잔차 (모델 - 실측), W/m²"); ax[0].legend(frameon=False, fontsize=8.5, loc="lower left")
ax[0].set_title("① 학습 3일에서 남은 오차는 검증 후반(12/29~1/2) 과소예측", loc="left", fontsize=10.5)
F = pd.read_csv(OUT / "fine_501_best.csv"); A = pd.read_csv("results/explore_501/A_best.csv")
f = F[(F.case == "tr_shift") & (F.train_days == 3)].iloc[0]; c = F[(F.case == "tr_cap") & (F.train_days == 3)].iloc[0]
T = pd.read_csv(OUT / "tsi_offset.csv", dtype={"unit": str}); t = T[(T.unit == "501") & (T.train_days == 3) & (T.W == 24)].iloc[0]
B = [("보정 없는\n기준", f.hfm_test, fc.COL["hfm"]), ("λ 만", f.lam_only_test, fc.COL["lam"]),
     ("복사온도 이동\n5분 간격", f.test_rmse, fc.COL["tr_shift"]), ("복사온도 이동\n+ 열용량 촘촘히", c.test_rmse, "#7b5ea7"),
     ("실내온도\n고정 +0.5 K", A[A.train_days == 3].test.iloc[0], "#888888"), ("표면온도로 정한\n실내온도 오프셋", t.test_rmse, "#c2185b"),
     ("(참고) 검증으로\n고른 최선 이동", f.testbest_rmse, "#dddddd")]
x = np.arange(len(B)); ax[1].bar(x, [b[1] for b in B], .6, color=[b[2] for b in B], edgecolor=["none"] * 6 + ["#888888"])
for xx, b in zip(x, B): ax[1].text(xx, b[1], f"{b[1]:.3f}", ha="center", va="bottom", fontsize=8.5)
ax[1].set_xticks(x); ax[1].set_xticklabels([b[0] for b in B], fontsize=7.8); ax[1].set_ylabel("검증 RMSE, W/m²")
ax[1].set_title("② 501호 학습 3일 검증 오차: 격자를 촘촘히 해도 0.38 근처,\n후반 실내온도 어긋남을 넣어야 0.30", loc="left", fontsize=10.5)
for a in ax:
    a.grid(axis="y", alpha=.25)
    for s in ("top", "right"): a.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "fig_501_3d.png", dpi=140)
