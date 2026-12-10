"""bc_sweep 에서 학습 3일이 고른 값으로 열류 비교: 실측 / λ + 복사온도 이동(기준) / + 인자 하나."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, explore_params as ep, final_compare as fc, tro_damp as td
OUT = fc.OUT; fc.prep(); matplotlib, plt = fc._plt(); T = pd.read_csv(OUT / "bc_sweep.csv", dtype={"unit": str})
VARS = [("ti_off", "실내온도 오프셋", "K", 0.0), ("to_off", "복도온도 오프셋", "K", 0.0), ("hci", "실내 대류계수", "", 1.7), ("hco", "복도 대류계수", "", 4.2)]
for u in (sys.argv[1:] or ["607", "606", "501"]):
    d = ep.mv.get(u, True)[0]; qm, tr, m = ep.data(u)[2], ep.data(u)[3][0], ep.data(u)[5]; day = np.arange(len(qm)) / 1440
    W = {"학습": tr & m, "4일째~": m & (day >= 3), "12/24~27": m & (day >= 3) & (day < 7), "12/28~": m & (day >= 7)}
    sc = lambda q: {k: float(np.sqrt(np.mean((q - qm)[w] ** 2))) for k, w in W.items()}
    g0 = T[(T.unit == u) & (T["var"] == "ti_off") & (T.value == 0)].iloc[0]; q0, U0 = fc.predict(u, td.P(u, 0.0), float(g0.lam), 0); e0 = sc(q0)
    fig, ax = plt.subplots(4, 2, figsize=(19, 15), gridspec_kw=dict(width_ratios=[2.4, 1]), sharex="col")
    for i, (k, nm, un, d0) in enumerate(VARS):
        g = T[(T.unit == u) & (T["var"] == k)]; bt = g.loc[g.train.idxmin()]
        edge = " · 범위 끝" if bt.value in (g.value.min(), g.value.max()) else ""
        q1, U1 = fc.predict(u, {**td.P(u, 0.0), k: float(bt.value)}, float(bt.lam), 0); e1 = sc(q1)
        dv = (e1["4일째~"] / e0["4일째~"] - 1) * 100; col = "#c2185b" if dv > 0 else "#1a9e5a"
        vs = f"{bt.value:+g}" if un else f"{bt.value:g}"
        lab1 = f"+ {nm} {vs}{un} (학습 선택{edge})  U {U1:.3f}"
        df = pd.DataFrame({"meas": qm, "b": q0, "c": q1}, index=d.index).where(np.repeat(m[:, None], 3, 1)).resample("30min").mean()
        a = ax[i, 0]; a.plot(df.index, df.meas, c="#191919", lw=1.8, label="실측")
        a.plot(df.index, df.b, c=fc.COL["tr_shift"], lw=1.2, label=f"λ + 복사온도 이동 (기준)  U {U0:.3f}")
        a.plot(df.index, df.c, c="#257de0", lw=1.2, label=lab1)
        a.axvspan(d.index[0], d.index[0] + pd.Timedelta(days=3), color="#257de0", alpha=.08, lw=0)
        a.text(.995, .03, f"4일째~ RMSE  기준 {e0['4일째~']:.3f} → {e1['4일째~']:.3f} ({dv:+.0f}%)\n12/24~27  {e0['12/24~27']:.3f} → {e1['12/24~27']:.3f}   12/28~  {e0['12/28~']:.3f} → {e1['12/28~']:.3f}\n학습 3일  {e0['학습']:.3f} → {e1['학습']:.3f}",
               transform=a.transAxes, ha="right", va="bottom", fontsize=9, color=col, bbox=dict(fc="white", ec=col, alpha=.92))
        a.set_title(f"{'①②③④'[i]} {nm}: 기본 {d0:g} → 학습이 고른 {bt.value:g}{un}", loc="left", fontsize=11)
        a.legend(frameon=False, fontsize=8.5, loc="upper left"); a.set_ylabel("열류, W/m²")
        a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d"))
        b = ax[i, 1]; dd = None
        for j, (q, c, lb) in enumerate([(q0, fc.COL["tr_shift"], "기준"), (q1, "#257de0", f"{nm} {vs}")]):
            r = pd.Series(np.where(m, q - qm, np.nan), index=d.index).resample("1D").mean(); dd = r.index
            b.bar(np.arange(len(r)) + (j - .5) * .38, r.values, .36, color=c, label=lb)
        b.set_xticks(np.arange(len(dd))); b.set_xticklabels([f"{t:%d}" for t in dd]); b.axhline(0, c="k", lw=.7)
        b.axvspan(-.5, 2.5, color="#257de0", alpha=.08, lw=0); b.legend(frameon=False, fontsize=8); b.set_ylabel("일평균 잔차 (모델-실측)")
        if i == 3: b.set_xlabel("12월 날짜")
        for a in ax[i]:
            a.grid(alpha=.25)
            for s in ("top", "right"): a.spines[s].set_visible(False)
    fig.suptitle(f"{u}호: λ + 복사온도 이동(주황) 위에 인자 하나씩 학습 3일로 고른 값(파랑)을 넣었을 때 열류 — 숫자 빨강 = 나빠짐, 초록 = 좋아짐", fontsize=12.5)
    fig.tight_layout(); fig.savefig(OUT / f"fig_bc_flux_{u}.png", dpi=120); print(u, "done")
