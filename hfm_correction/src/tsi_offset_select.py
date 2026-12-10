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


def plot_final():
    import tsi_offset as to
    Pk = pickle.load(open(OUT / "tsi_offset.pkl", "rb"))
    for wi, N in enumerate(fc.TRAINS):
        fig, ax = plt.subplots(3, 2, figsize=(16, 10.5), sharex=True, gridspec_kw=dict(width_ratios=[3, 1]))
        for i, u in enumerate(ep.UNITS):
            d = ep.mv.get(u, True)[0]; m = ep.data(u)[5]; Pr = pd.read_csv(OUT / f"pred_{u}_train{N}.csv", index_col=0)
            r = R[(R.unit == u) & (R.train_days == N)].iloc[0]; use = bool(r["apply"]); q, off = Pk[(u, wi, W)]
            df = pd.DataFrame(dict(meas=ep.data(u)[2], hfm=Pr.hfm.values, tr=Pr.tr_shift.values, new=q), index=d.index)
            df = df.where(np.repeat(m[:, None], 4, 1)).resample("30min").mean(); a = ax[i, 0]
            a.plot(df.index, df.meas, c="#191919", lw=1.7, label="실측")
            a.plot(df.index, df.hfm, c=fc.COL["hfm"], lw=1.1, label=f"열류계법 U 역산 (보정 없음, 기준) → 검증 RMSE {r.hfm:.2f}")
            a.plot(df.index, df.tr, c=fc.COL["tr_shift"], lw=1.1, label=f"λ + 복사온도 시간 이동 → {r.tr_shift:.2f}" + ("  ← 최종" if not use else ""))
            if use:
                a.plot(df.index, df.new, c="#c2185b", lw=1.2, label=f"+ 표면온도로 정한 실내온도 오프셋 ({W}시간 평활) → {r.tsi_off:.2f}  ← 최종")
            a.axvspan(d.index[0], d.index[0] + pd.Timedelta(days=N), color="#257de0", alpha=.08, lw=0)
            a.axvspan(d.index[0] + pd.Timedelta(days=fc.TEST0), d.index[-1], color="#f47230", alpha=.06, lw=0)
            a.set_title(f"{u}호 열류  (최종 U {r.U_final:.3f}, 기준 U {r.U_hfm:.3f})", loc="left", fontsize=11)
            a.set_ylabel("W/m²"); a.grid(alpha=.25); a.legend(frameon=False, fontsize=8, loc="lower left")
            b = ax[i, 1]; b.plot(d.index, off, c="#c2185b" if use else "#9aa0a6"); b.axhline(0, c="k", lw=.7); b.grid(alpha=.25)
            b.set_title(f"{u}호 실내온도 오프셋 (K): " + ("적용" if use else "적용 안 함") + f"\n추세 {r.slope_K_per_day:+.3f} K/일, p = {r.p:.3f}", loc="left", fontsize=9.5)
        for a in ax[-1]: a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d"))
        ax[-1, 1].xaxis.set_major_locator(matplotlib.dates.DayLocator(interval=3))
        fig.suptitle(f"학습 {N}일 최종: 오프셋 추세가 유의한 호실(p < {PCUT})에만 표면온도 오프셋 적용 (검증 기간 열류는 쓰지 않음)", fontsize=12)
        fig.tight_layout(); fig.savefig(OUT / f"fig_flux_train{N}_final.png", dpi=140); plt.close(fig)


plot_final()
