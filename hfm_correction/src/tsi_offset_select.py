"""표면온도 보정을 쓸 호실을 온도만으로 고르는 기준.
기준: 24시간 평활 보정값의 일평균이 시간에 따라 유의하게 한 방향으로 변하는가 (선형 추세 p < 0.05).
      보정값은 Ti, To, Tsi 로만 계산되므로 이 판단에 열류는 쓰이지 않는다."""
import sys; sys.path.insert(0, "src")
import pickle, numpy as np, pandas as pd
from scipy import stats
import explore_params as ep, final_compare as fc
OUT = fc.OUT; W = 24; PCUT = 0.05
fc.prep(); P = pickle.load(open(OUT / "tsi_offset.pkl", "rb"))
T = pd.read_csv(OUT / "tsi_offset.csv", dtype={"unit": str}); S0 = pd.read_csv(OUT / "summary.csv", dtype={"unit": str})
rows, D = [], {}
for wi, N in enumerate(fc.TRAINS):
    for u in ep.UNITS:
        d = ep.mv.get(u, True)[0]; s = pd.Series(P[(u, wi, W)][1], index=d.index)
        g = s[s.index >= d.index[0] + pd.Timedelta(days=1)].resample("1D").mean().dropna(); D[(u, N)] = g
        r = stats.linregress(np.arange(len(g)), g.values); use = r.pvalue < PCUT
        S = lambda c: S0[(S0.unit == u) & (S0.train_days == N) & (S0.case == c)].iloc[0]
        t = T[(T.unit == u) & (T.train_days == N) & (T.W == W)].iloc[0]
        fin = t if use else S("tr_shift")
        rows.append(dict(unit=u, train_days=N, slope_K_per_day=r.slope, p=r.pvalue, apply=use,
                         hfm=S("hfm").test_rmse, tr_shift=S("tr_shift").test_rmse, tsi_off=t.test_rmse, final=fin.test_rmse,
                         U_hfm=S("hfm").U, U_final=fin.U))
R = pd.DataFrame(rows); R.to_csv(OUT / "tsi_offset_select.csv", index=False); print(R.round(4).to_string(index=False))

matplotlib, plt = fc._plt()
fig, ax = plt.subplots(1, 3, figsize=(17, 5), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
C = {"607": "#2a6fdb", "606": "#e07b00", "501": "#1a9e5a"}
for u in ep.UNITS:
    g = D[(u, 3)]; r = R[(R.unit == u) & (R.train_days == 3)].iloc[0]; x = np.arange(len(g)); f = stats.linregress(x, g.values)
    ax[0].plot(g.index, g.values, "o-", c=C[u], label=f"{u}호: 기울기 {r.slope_K_per_day:+.3f} K/일, p = {r.p:.3f} → " + ("적용" if r["apply"] else "적용 안 함"))
    ax[0].plot(g.index, f.intercept + f.slope * x, "--", c=C[u], lw=1)
ax[0].axhline(0, c="k", lw=.7); ax[0].set_title("① 판단 기준: 표면온도로 계산한 실내온도 보정값 (일평균, 학습 3일)", loc="left", fontsize=10)
ax[0].set_ylabel("K"); ax[0].legend(frameon=False, fontsize=8); ax[0].grid(alpha=.25)
ax[0].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d"))
for a, N in zip(ax[1:], fc.TRAINS):
    x = np.arange(3); sub = R[R.train_days == N].set_index("unit").loc[ep.UNITS]
    for k, (c, lab, col) in enumerate([("hfm", "열류계법 U 역산 (보정 없음)", fc.COL["hfm"]), ("tr_shift", "λ + 복사온도 시간 이동", fc.COL["tr_shift"]),
                                       ("final", "최종 (기준에 따라 표면온도 보정 추가)", "#c2185b")]):
        a.bar(x + (k - 1) * .27, sub[c], .25, color=col, label=lab)
        for xx, v in zip(x + (k - 1) * .27, sub[c]): a.text(xx, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    a.set_xticks(x); a.set_xticklabels([f"{u}호" + (" (보정 적용)" if sub.loc[u, "apply"] else "") for u in ep.UNITS])
    a.set_title(f"② 검증 열류 오차, 학습 {N}일" if N == 3 else f"③ 검증 열류 오차, 학습 {N}일", loc="left", fontsize=10)
    a.set_ylabel("RMSE, W/m²"); a.grid(axis="y", alpha=.25); a.legend(frameon=False, fontsize=8)
    for s in ("top", "right"): a.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "fig_tsi_offset_select.png", dpi=140)
