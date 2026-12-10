"""그림: 607호 학습 3일 — 실내 대류계수를 올리는 것(hci 2.5, 3.5) vs 실내 복사온도를 0.3 K 올리는 것(hci 1.7 그대로).
위 = 열류, 아래 = 실내 표면온도, 오른쪽 = 날짜별 평균 차. λ 는 각 경우 열류로 맞춘 값 (troff_test, lagq_test)."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from multiprocessing import Pool
import explore_params as ep, final_compare as fc, bc_sweep_fine as bf, tsi_check as tc
OUT = fc.OUT; u, N = "607", 3
A = pd.read_csv(OUT / "troff_test_607.csv"); B = pd.read_csv(OUT / "lagq_test_607.csv")
row = lambda T, **k: T[np.logical_and.reduce([np.isclose(T[a], v) for a, v in k.items()])].iloc[0]
C = [("λ + 복사온도 이동 (hci 1.7)", 1.7, 0.0, row(A, hci=1.7, tr_off=0), fc.COL["tr_shift"]),
     ("hci 2.5", 2.5, 0.0, row(A, hci=2.5, tr_off=0), "#6a4ce2"),
     ("hci 3.5", 3.5, 0.0, row(B, hci=3.5, lag_q=0), "#9aa0a6"),
     ("hci 1.7 + 실내 복사온도 +0.3 K", 1.7, 0.3, row(A, hci=1.7, tr_off=0.3), "#257de0")]
def job(c):
    nm, h, to, r, col = c; p = {**bf.base(u, N), "hci": h, "tr_off": to}; return tc.sim_tsi(u, p, float(r.lam), 0)
if __name__ == "__main__":
    matplotlib, plt = fc._plt(); fc.prep()
    with Pool(4) as pool: R = pool.map(job, C)
    d = ep.mv.get(u, True)[0]; qm, m = ep.data(u)[2], ep.data(u)[5]; Tm = ep.tsi(u); n = len(qm); day = np.arange(n) / 1440
    ok = m & np.isfinite(Tm) & (day >= 180 / 1440); g = np.arange(n) // 30; idx = d.index[::30][:g.max() + 1]
    m30 = lambda y: pd.Series(np.where(ok, y, np.nan)).groupby(g).mean().values[:len(idx)]
    fig, ax = plt.subplots(2, 2, figsize=(20, 10), gridspec_kw=dict(width_ratios=[2.4, 1]))
    for r_, (meas, lab, un) in enumerate([(qm, "열류", "W/m²"), (Tm, "실내 표면온도", "K")]):
        a, b = ax[r_]; M = m30(meas); a.plot(idx, M, c="#191919", lw=1.9, label="실측", zorder=5)
        for j, ((nm, h, to, rr, col), (q, T, U)) in enumerate(zip(C, R)):
            y = q if r_ == 0 else T; e = (y - meas)[ok & (day >= N)]; rm = float(np.sqrt(np.mean(e ** 2)))
            a.plot(idx, m30(y), c=col, lw=1.3, label=f"{nm}: 검증 {rm:.3f} {un}" + (f", U {U:.3f}" if r_ == 0 else ""))
            dd = pd.Series(m30(y) - M, index=idx).resample("1D").mean(); b.bar(np.arange(len(dd)) + (j - 1.5) * .2, dd.values, .19, color=col)
        a.axvspan(d.index[0], d.index[0] + pd.Timedelta(days=N), color="#257de0", alpha=.08, lw=0); b.axvspan(-.5, N - .5, color="#257de0", alpha=.08, lw=0)
        b.axhline(0, c="k", lw=.7); b.set_xticks(np.arange(len(dd))); b.set_xticklabels([f"{t:%d}" for t in dd.index], fontsize=8)
        a.set_title(f"607호 · {lab} (30분 평균, 파란 칸 = 학습 3일)", loc="left", fontsize=11); b.set_title(f"날짜별 평균 차 (모델 - 실측), {un}", loc="left", fontsize=10)
        a.set_ylabel(f"{lab}, " + ("W/m²" if r_ == 0 else "°C")); a.legend(frameon=False, fontsize=8.5, loc="upper right" if r_ == 0 else "lower right"); a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d"))
        if r_ == 0: a.set_ylim(np.nanmin(M[6:]) - 1.5, np.nanmax(M[6:]) + 1.0)
        for c in (a, b): c.grid(alpha=.25); [c.spines[s].set_visible(False) for s in ("top", "right")]
    fig.suptitle("607호: 대류계수를 올리면 표면온도는 맞지만 열류가 나빠짐 — 대류계수는 그대로 두고 실내 복사온도를 0.3 K 올리면 둘 다 맞음 (바닥 난방)", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 1 - 0.5 / fig.get_figheight()]); fig.savefig(OUT / "fig_troff_607.png", dpi=110); print("ok")
