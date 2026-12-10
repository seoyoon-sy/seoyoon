"""501호 정리: 보정 없음 / λ + 복사온도 이동 / λ + 복사온도 이동 + 복도 복사온도 완화 (학습 3일)."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, explore_params as ep, final_compare as fc, tro_damp as td
OUT = fc.OUT; u = sys.argv[1] if len(sys.argv) > 1 else "501"; fc.prep(); matplotlib, plt = fc._plt()
T = pd.read_csv(OUT / "tro_damp_fine2.csv", dtype={"unit": str}); T = T[T.unit == u]
b0 = T[T.c == 0].iloc[0]; b1 = T.loc[T.train.idxmin()]; REF = b1.c == 0
if REF: b1 = T[np.isclose(T.c, 0.14)].iloc[0]          # 학습이 c = 0 을 고르면 501호 학습값 0.14 를 참고로 적용                       # c 는 학습 3일 오차 최소 (0.02 간격)
d = ep.mv.get(u, True)[0]; qm, tr, m = ep.data(u)[2], ep.data(u)[3][0], ep.data(u)[5]; day = np.arange(len(qm)) / 1440
Pr = pd.read_csv(OUT / f"pred_{u}_train3.csv", index_col=0); S0 = td.S0[(td.S0.unit == u) & (td.S0.train_days == 3)]
b0_tr = td.P(u, 0.0)["tr_shift"]; q0, U0 = fc.predict(u, td.P(u, 0.0), float(b0.lam), 0); q1, U1 = fc.predict(u, td.P(u, float(b1.c)), float(b1.lam), 0)
C = [("보정 없음 (기준)", Pr.hfm.values, S0[S0.case == "hfm"].lam.iloc[0], S0[S0.case == "hfm"].U.iloc[0], "—", fc.COL["hfm"]),
     ("λ + 복사온도 이동", q0, b0.lam, U0, f"복사온도 {b0_tr:.0f}분, c = 0", fc.COL["tr_shift"]),
     (("λ + 복사온도 이동 + 복도 완화 (참고: 학습은 c = 0 선택)" if REF else "λ + 복사온도 이동 + 복도 완화"), q1, b1.lam, U1, f"복사온도 {b0_tr:.0f}분, c = {b1.c:.2f}" + (" (참고값)" if REF else ""), "#c2185b")]
W = {"학습 3일": tr & m, "4일째~ 전체": m & (day >= 3), "12/24~27": m & (day >= 3) & (day < 7), "12/28~": m & (day >= 7)}
rows = []
for nm, q, lam, U, par, _ in C:
    r = q - qm; row = dict(방법=nm, 보정값=par, λ=round(float(lam), 4), U=round(float(U), 3))
    for k, w in W.items():
        e = float(np.sqrt(np.mean(r[w] ** 2))); row[f"{k} RMSE"] = round(e, 3); row[f"{k} %"] = round(100 * e / qm[w].mean(), 1)
    rows.append(row)
R = pd.DataFrame(rows); R.to_csv(OUT / f"report_{u}.csv", index=False, encoding="utf-8-sig"); print(R.to_string(index=False))
fig, ax = plt.subplots(2, 1, figsize=(14, 9.5), gridspec_kw=dict(height_ratios=[1.4, 1]))
df = pd.DataFrame({"meas": qm, **{c[0]: c[1] for c in C}}, index=d.index).where(np.repeat(m[:, None], 4, 1)).resample("30min").mean()
a = ax[0]; a.plot(df.index, df.meas, c="#191919", lw=1.8, label="실측")
for (nm, q, lam, U, par, col), r in zip(C, rows):
    a.plot(df.index, df[nm], c=col, lw=1.2, label=f"{nm}  (U {U:.3f})  → 4일째~ {r['4일째~ 전체 RMSE']:.2f} ({r['4일째~ 전체 %']}%), 12/24~27 {r['12/24~27 RMSE']:.2f}, 12/28~ {r['12/28~ RMSE']:.2f}")
a.axvspan(d.index[0], d.index[0] + pd.Timedelta(days=3), color="#257de0", alpha=.08, lw=0)
a.text(d.index[0] + pd.Timedelta(hours=3), df.max().max(), "학습 3일", color="#1757ac", va="top")
a.set_ylabel("열류, W/m²"); a.legend(frameon=False, fontsize=8.5, loc="lower left"); a.set_title(f"① {u}호 열류 (30분 평균)", loc="left")
a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d"))
b = ax[1]; dd = None
for k, (nm, q, *_, col) in enumerate(C):
    r = pd.Series(np.where(m, q - qm, np.nan), index=d.index).resample("1D").mean(); dd = r.index
    b.bar(np.arange(len(r)) + (k - 1) * .27, r.values, .25, color=col, label=nm)
b.set_xticks(np.arange(len(dd))); b.set_xticklabels([f"{t:%m/%d}" for t in dd]); b.axhline(0, c="k", lw=.7)
b.axvspan(-.5, 2.5, color="#257de0", alpha=.08, lw=0); b.set_ylabel("일평균 잔차 (모델 - 실측), W/m²")
b.legend(frameon=False, fontsize=8.5); b.set_title("② 일별 잔차", loc="left")
for a in ax:
    a.grid(alpha=.25)
    for s in ("top", "right"): a.spines[s].set_visible(False)
fig.suptitle(f"{u}호, 학습 3일: 복사온도 이동 vs 복사온도 이동 + 복도 복사온도 완화 (보정값은 학습 3일 열류로만 선택)", fontsize=12)
fig.tight_layout(); fig.savefig(OUT / f"fig_report_{u}.png", dpi=150)
