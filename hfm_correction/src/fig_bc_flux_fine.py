"""bc_sweep_fine: 학습 N일이 고른 값으로 열류 비교 (호실마다 한 장, 인자 6개 = 6줄). 실행: python src/fig_bc_flux_fine.py N [호실...]"""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, explore_params as ep, final_compare as fc, bc_sweep_fine as bf
OUT = fc.OUT; fc.prep(); matplotlib, plt = fc._plt(); N = int(sys.argv[1]); wi = bf.NS.index(N)
T = pd.read_csv(OUT / "bc_sweep_fine.csv", dtype={"unit": str}); T = T[T.train_days == N].drop_duplicates(["unit", "var", "value"])
VARS = [("ti_off", "실내온도 오프셋(공기+복사)", "K", 0.0), ("tr_off", "실내 복사온도만 오프셋", "K", 0.0), ("hci", "실내 대류계수", "", 1.7),
        ("to_off", "복도온도 오프셋", "K", 0.0), ("hco", "복도 대류계수", "", 4.2), ("c", "복도 복사온도 완화 c", "", 0.0)]
VK = "4일째~" if N == 3 else "12/28~"
for u in (sys.argv[2:] or ["607", "606", "501"]):
    V = [x for x in VARS if ((T.unit == u) & (T["var"] == x[0])).sum() >= 5]
    if not V or not ((T.unit == u) & (T["var"] == "ti_off")).any(): print(u, N, "아직 없음"); continue
    d = ep.mv.get(u, True)[0]; qm, tr, m = ep.data(u)[2], ep.data(u)[3][wi], ep.data(u)[5]; day = np.arange(len(qm)) / 1440
    W = {"학습": tr & m, VK: m & (day >= N), "12/24~27": m & (day >= 3) & (day < 7), "12/28~": m & (day >= 7)}
    sc = lambda q: {k: float(np.sqrt(np.mean((q - qm)[w] ** 2))) for k, w in W.items()}
    g0 = T[(T.unit == u) & (T["var"] == "ti_off") & np.isclose(T.value, 0)].iloc[0]; q0, U0 = fc.predict(u, bf.base(u, N), float(g0.lam), wi); e0 = sc(q0)
    fig, ax = plt.subplots(len(V), 2, figsize=(19, 3.7 * len(V) + 1.2), squeeze=False, gridspec_kw=dict(width_ratios=[2.4, 1]), sharex="col")
    for i, (k, nm, un, d0) in enumerate(V):
        g = T[(T.unit == u) & (T["var"] == k)]; bt = g.loc[g.train.idxmin()]
        edge = " · 범위 끝" if bt.value in (g.value.min(), g.value.max()) else ""
        p = bf.base(u, N); p["tro_damp" if k == "c" else k] = float(bt.value)
        q1, U1 = fc.predict(u, p, float(bt.lam), wi); e1 = sc(q1)
        dv = (e1[VK] / e0[VK] - 1) * 100; col = "#c2185b" if dv > 0.5 else ("#1a9e5a" if dv < -0.5 else "#444444")
        vs = f"{bt.value:+g}" if un else f"{bt.value:g}"
        df = pd.DataFrame({"meas": qm, "b": q0, "c": q1}, index=d.index).where(np.repeat(m[:, None], 3, 1)).resample("30min").mean()
        a = ax[i, 0]; a.plot(df.index, df.meas, c="#191919", lw=1.8, label="실측")
        a.plot(df.index, df.b, c=fc.COL["tr_shift"], lw=1.2, label=f"λ + 복사온도 이동 (기준)  U {U0:.3f}")
        a.plot(df.index, df.c, c="#257de0", lw=1.2, label=f"+ {nm} {vs}{un} (학습 선택{edge})  U {U1:.3f}")
        a.axvspan(d.index[0], d.index[0] + pd.Timedelta(days=N), color="#257de0", alpha=.08, lw=0)
        extra = f"\n12/24~27  {e0['12/24~27']:.3f} → {e1['12/24~27']:.3f}   12/28~  {e0['12/28~']:.3f} → {e1['12/28~']:.3f}" if N == 3 else ""
        a.text(.995, .03, f"{VK} RMSE  기준 {e0[VK]:.3f} → {e1[VK]:.3f} ({dv:+.0f}%){extra}\n학습 {N}일  {e0['학습']:.3f} → {e1['학습']:.3f}",
               transform=a.transAxes, ha="right", va="bottom", fontsize=9, color=col, bbox=dict(fc="white", ec=col, alpha=.92))
        a.set_title(f"{'①②③④⑤⑥'[VARS.index((k, nm, un, d0))]} {nm}: 기본 {d0:g} → 학습이 고른 {bt.value:g}{un}", loc="left", fontsize=11)
        a.legend(frameon=False, fontsize=8.5, loc="upper left"); a.set_ylabel("열류, W/m²"); a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d"))
        b = ax[i, 1]; dd = None
        for j, (q, c, lb) in enumerate([(q0, fc.COL["tr_shift"], "기준"), (q1, "#257de0", f"{nm} {vs}")]):
            r = pd.Series(np.where(m, q - qm, np.nan), index=d.index).resample("1D").mean(); dd = r.index
            b.bar(np.arange(len(r)) + (j - .5) * .38, r.values, .36, color=c, label=lb)
        b.set_xticks(np.arange(len(dd))); b.set_xticklabels([f"{t:%d}" for t in dd]); b.axhline(0, c="k", lw=.7)
        b.axvspan(-.5, N - .5, color="#257de0", alpha=.08, lw=0); b.legend(frameon=False, fontsize=8); b.set_ylabel("일평균 잔차 (모델-실측)")
        if i == len(V) - 1: b.set_xlabel("12월 날짜")
        for a in ax[i]:
            a.grid(alpha=.25)
            for s in ("top", "right"): a.spines[s].set_visible(False)
    fig.suptitle(f"{u}호, 학습 {N}일: λ + 복사온도 이동(주황) 위에 인자 하나씩 학습으로 고른 값(파랑) — ①~③ 실내 쪽, ④~⑥ 복도 쪽 · 숫자 빨강 = 나빠짐, 초록 = 좋아짐" + ("" if len(V) == 6 else f"  [중간: {len(V)}/6 인자 계산됨]"), fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 1 - 0.5 / fig.get_figheight()]); fig.savefig(OUT / f"fig_bc_flux_fine_{u}_{N}d.png", dpi=105); print(u, N, "done", flush=True)
