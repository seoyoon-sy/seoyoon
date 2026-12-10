import sys; sys.path.insert(0, "src")
import pickle, numpy as np, pandas as pd, explore_params as ep, final_compare as fc
OUT = fc.OUT; fc.prep(); matplotlib, plt = fc._plt(); W = 24
K = pickle.load(open(OUT / "tsi_offset2.pkl", "rb")); T = pd.read_csv(OUT / "tsi_offset2.csv", dtype={"unit": str})
S0 = pd.read_csv(OUT / "summary.csv", dtype={"unit": str})
fig, ax = plt.subplots(3, 2, figsize=(16, 10.5), sharex=True, gridspec_kw=dict(width_ratios=[3, 1]))
for i, u in enumerate(ep.UNITS):
    d = ep.mv.get(u, True)[0]; m = ep.data(u)[5]; Pr = pd.read_csv(OUT / f"pred_{u}_train3.csv", index_col=0)
    q0, _ = K[(u, 0)]; q, off = K[(u, W)]; t0 = T[(T.unit == u) & (T.W == 0)].iloc[0]; t = T[(T.unit == u) & (T.W == W)].iloc[0]
    h = S0[(S0.unit == u) & (S0.train_days == 3) & (S0.case == "hfm")].iloc[0]
    hd = np.asarray((d.index - d.index[0]).total_seconds() / 86400); r = Pr.hfm.values - ep.data(u)[2]
    hs = lambda w: np.sqrt(np.mean(r[m & w] ** 2))
    df = pd.DataFrame(dict(meas=ep.data(u)[2], hfm=Pr.hfm.values, tr=q0, new=q), index=d.index).where(np.repeat(m[:, None], 4, 1)).resample("30min").mean()
    a = ax[i, 0]; a.plot(df.index, df.meas, c="#191919", lw=1.7, label="실측")
    a.plot(df.index, df.hfm, c=fc.COL["hfm"], lw=1.1, label=f"보정 없음 (기준)  → 4일째~ {hs(hd >= 3):.2f}, 12/24~27 {hs((hd >= 3) & (hd < 7)):.2f}, 12/28~ {hs(hd >= 7):.2f}")
    a.plot(df.index, df.tr, c=fc.COL["tr_shift"], lw=1.1, label=f"λ + 복사온도 이동  → {t0.after3:.2f}, {t0.d24_27:.2f}, {t0.d28:.2f}")
    a.plot(df.index, df.new, c="#c2185b", lw=1.2, label=f"+ 표면온도 오프셋 (학습 3일은 0)  → {t.after3:.2f}, {t.d24_27:.2f}, {t.d28:.2f}")
    for sp, c_, al in [((0, 3), "#257de0", .08), ((7, 13.5), "#f47230", .05)]:
        a.axvspan(d.index[0] + pd.Timedelta(days=sp[0]), min(d.index[-1], d.index[0] + pd.Timedelta(days=sp[1])), color=c_, alpha=al, lw=0)
    a.set_title(f"{u}호 열류 (학습 3일, 범례 숫자: 4일째~ / 12/24~27 / 12/28~ RMSE)", loc="left", fontsize=10.5); a.set_ylabel("W/m²"); a.grid(alpha=.25)
    a.legend(frameon=False, fontsize=8, loc="lower left")
    b = ax[i, 1]; b.plot(d.index, off, c="#c2185b"); b.axhline(0, c="k", lw=.7); b.grid(alpha=.25)
    b.axvspan(d.index[0], d.index[0] + pd.Timedelta(days=3), color="#257de0", alpha=.08, lw=0); b.set_title(f"{u}호 실내온도 오프셋 (K)", loc="left", fontsize=10)
for a in ax[-1]: a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d"))
ax[-1, 1].xaxis.set_major_locator(matplotlib.dates.DayLocator(interval=3))
fig.suptitle("표면온도 오프셋 수정판: 학습 3일 동안은 오프셋 0, 그 뒤부터만 더함 (열류는 안 씀)", fontsize=12)
fig.tight_layout(); fig.savefig(OUT / "fig_flux_train3_tsioff2.png", dpi=140)
