"""최종: 학습 3일, λ + 복사온도 시간 이동 + 복도 복사온도 완화 c (학습으로 선택). 평가는 4일째부터 전체."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, explore_params as ep, final_compare as fc, tro_damp as td
from calibrate_cap import parabola
OUT = fc.OUT; fc.prep(); matplotlib, plt = fc._plt()
T = pd.concat([pd.read_csv(OUT / "tro_damp.csv", dtype={"unit": str}), pd.read_csv(OUT / "tro_damp_fine.csv", dtype={"unit": str})], ignore_index=True)
sel = T.loc[T.groupby("unit").train_sse.idxmin()].set_index("unit"); rows = []
fig, ax = plt.subplots(3, 2, figsize=(16, 10.5), sharex=True, gridspec_kw=dict(width_ratios=[3, 1]))
for i, u in enumerate(ep.UNITS):
    d = ep.mv.get(u, True)[0]; m = ep.data(u)[5]; qm = ep.data(u)[2]; Pr = pd.read_csv(OUT / f"pred_{u}_train3.csv", index_col=0)
    c = float(sel.loc[u, "c"]); p = td.P(u, c); q, U = fc.predict(u, p, float(sel.loc[u, "lam"]), 0)
    day = np.arange(len(q)) / 1440; W = {"4일째~": day >= 3, "12/24~27": (day >= 3) & (day < 7), "12/28~": day >= 7}
    sc = lambda x: {k: float(np.sqrt(np.mean((x - qm)[m & w] ** 2))) for k, w in W.items()}
    s_h, s_t, s_f = sc(Pr.hfm.values), sc(Pr.tr_shift.values), sc(q)
    S0 = td.S0[(td.S0.unit == u) & (td.S0.train_days == 3)]
    rows += [dict(unit=u, case=k, c=cc, U=uu, **s) for k, cc, uu, s in [("보정 없음", np.nan, S0[S0.case == "hfm"].U.iloc[0], s_h),
             ("λ + 복사온도 이동", 0, S0[S0.case == "tr_shift"].U.iloc[0], s_t), ("최종 (+ 복도 복사온도 완화)", c, U, s_f)]]
    f = lambda s: " / ".join(f"{v:.2f}" for v in s.values())
    df = pd.DataFrame(dict(meas=qm, hfm=Pr.hfm.values, tr=Pr.tr_shift.values, new=q), index=d.index).where(np.repeat(m[:, None], 4, 1)).resample("30min").mean()
    a = ax[i, 0]; a.plot(df.index, df.meas, c="#191919", lw=1.7, label="실측")
    a.plot(df.index, df.hfm, c=fc.COL["hfm"], lw=1.1, label=f"보정 없음 (기준)  → {f(s_h)}")
    a.plot(df.index, df.tr, c=fc.COL["tr_shift"], lw=1.1, label=f"λ + 복사온도 이동  → {f(s_t)}")
    a.plot(df.index, df.new, c="#c2185b", lw=1.3, label=f"+ 복도 복사온도 완화 c = {c:.2f} (학습으로 선택)  → {f(s_f)}")
    a.axvspan(d.index[0], d.index[0] + pd.Timedelta(days=3), color="#257de0", alpha=.08, lw=0)
    a.axvspan(d.index[0] + pd.Timedelta(days=3), d.index[-1], color="#f47230", alpha=.05, lw=0)
    a.set_title(f"{u}호 열류  (U: 기준 {rows[-3]['U']:.3f} → 최종 {U:.3f}; 범례 숫자 = RMSE 4일째~ / 12/24~27 / 12/28~)", loc="left", fontsize=10)
    a.set_ylabel("W/m²"); a.grid(alpha=.25); a.legend(frameon=False, fontsize=8, loc="lower left")
    To = ep.data(u)[1]; Tro = To + c * (p["tro_ref"] - To); b = ax[i, 1]
    b.plot(d.index, To, c="#191919", lw=1, label="복도 공기 (측정)"); b.plot(d.index, Tro, c="#c2185b", lw=1.2, label=f"벽이 보는 복도 복사온도 (c = {c:.2f})")
    b.axhline(p["tro_ref"], c="#257de0", ls=":", lw=1, label=f"학습 3일 평균 {p['tro_ref']:.1f} °C"); b.grid(alpha=.25)
    b.set_title(f"{u}호 복도 온도 (°C)", loc="left", fontsize=10); b.legend(frameon=False, fontsize=7.5)
for a in ax[-1]: a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d"))
ax[-1, 1].xaxis.set_major_locator(matplotlib.dates.DayLocator(interval=3))
fig.suptitle("학습 3일 최종: λ + 복사온도 시간 이동 + 복도 복사온도 완화 (c 는 학습 3일 열류로만 선택, 검증은 4일째부터 전체)", fontsize=12)
fig.tight_layout(); fig.savefig(OUT / "fig_flux_train3_tro.png", dpi=140)
R = pd.DataFrame(rows); R.to_csv(OUT / "final_tro.csv", index=False); print(R.round(3).to_string(index=False))
