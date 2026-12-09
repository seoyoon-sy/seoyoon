"""실내 환경온도 = 공기온도 + 시간에 따라 변하는 보정값.
보정값은 실측 벽 표면온도(Tsi)와 모델 표면온도의 차이로부터 계산한다 (열류는 쓰지 않음).
  off(t) = k * [LP_W(Tsi_실측 - Tsi_모델)(t) - 학습 기간 평균],  k = 1/(1 - U/h_i) (정상상태 관계, 학습 아님)
선택: 평활 창 W 와 λ 는 학습 기간 오차로만 정한다."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from multiprocessing import Pool
import explore_params as ep, final_compare as fc
from calibrate_cap import parabola
OUT = fc.OUT; WS = [0, 6, 12, 24, 48]          # 0 = 보정 없음(기준)
S0 = pd.read_csv(OUT / "summary.csv", dtype={"unit": str})


def lp(x, h): return pd.Series(x).rolling(h * 60, center=True, min_periods=h * 15).mean().values


def offset(u, wi, W):
    s = S0[(S0.unit == u) & (S0.train_days == fc.TRAINS[wi]) & (S0.case == "tr_shift")].iloc[0]
    p = {**ep.DEF, "tr_shift": float(s.value)}; tr = ep.data(u)[3][wi]; off = np.zeros(len(ep.data(u)[0]))
    if W == 0: return p, off
    for _ in range(3):                                     # 보정값이 모델 표면온도를 바꾸므로 몇 번 반복
        _, _, U = ep.sim(u, {**p, "ti_off": off}, float(s.lam)); d = ep.tsi(u) - ep.LAST["Tsi"]
        k = 1 / (1 - U / ep.LAST["hi_tot"].mean()); g = lp(d, W); g = np.where(np.isnan(g), np.nanmean(g), g)
        off = off + k * (g - np.mean(g[tr]))
    return p, off


def job(a):
    u, wi, W = a; p, off = offset(u, wi, W); qm, tr = ep.data(u)[2], ep.data(u)[3][wi]; r = []
    for lam in fc.LAMS:
        q0, X, U = ep.sim(u, {**p, "ti_off": off}, lam); r.append(ep.fitw(q0, X, qm, tr)[1])
    lam, sse, _ = parabola(fc.LAMS, np.array(r)); q, U = fc.predict(u, {**p, "ti_off": off}, lam, wi)
    return dict(unit=u, train_days=fc.TRAINS[wi], W=W, lam=lam, U=U, off_end=float(np.mean(off[-1440:])), **fc.score(q, u, wi)), q, off


if __name__ == "__main__":
    fc.prep(); J = [(u, wi, W) for u in ep.UNITS for wi in (0, 1) for W in WS]
    with Pool(4) as pool: R = pool.map(job, J)
    T = pd.DataFrame([r[0] for r in R]); T.to_csv(OUT / "tsi_offset.csv", index=False)
    best = T[T.W > 0].loc[lambda d: d.groupby(["unit", "train_days"]).train_rmse.idxmin()]
    pd.set_option("display.width", 200); print(T.round(3).to_string(index=False)); print("\n학습으로 고른 창:"); print(best.round(3).to_string(index=False))
    pickle = {(j[0], j[1], j[2]): (r[1], r[2]) for j, r in zip(J, R)}
    import pickle as pk; pk.dump(pickle, open(OUT / "tsi_offset.pkl", "wb"))


def plot(W=24):
    import pickle as pk; Pk = pk.load(open(OUT / "tsi_offset.pkl", "rb")); T = pd.read_csv(OUT / "tsi_offset.csv", dtype={"unit": str})
    matplotlib, plt = fc._plt()
    for wi, N in enumerate(fc.TRAINS):
        fig, ax = plt.subplots(len(ep.UNITS), 2, figsize=(16, 10.5), sharex=True, gridspec_kw=dict(width_ratios=[3, 1]))
        for i, u in enumerate(ep.UNITS):
            d = ep.mv.get(u, True)[0]; m = ep.data(u)[5]; Pr = pd.read_csv(OUT / f"pred_{u}_train{N}.csv", index_col=0)
            q, off = Pk[(u, wi, W)]
            df = pd.DataFrame(dict(meas=ep.data(u)[2], hfm=Pr.hfm.values, tr=Pr.tr_shift.values, new=q), index=d.index)
            df = df.where(np.repeat(m[:, None], 4, 1)).resample("30min").mean(); a = ax[i, 0]
            S = lambda c: S0[(S0.unit == u) & (S0.train_days == N) & (S0.case == c)].iloc[0].test_rmse
            t = T[(T.unit == u) & (T.train_days == N) & (T.W == W)].iloc[0]
            a.plot(df.index, df.meas, c="#191919", lw=1.7, label="실측")
            a.plot(df.index, df.hfm, c=fc.COL["hfm"], lw=1.1, label=f"열류계법 U 역산 (보정 없음, 기준) → 검증 RMSE {S('hfm'):.2f}")
            a.plot(df.index, df.tr, c=fc.COL["tr_shift"], lw=1.1, label=f"λ + 복사온도 시간 이동 → {S('tr_shift'):.2f}")
            a.plot(df.index, df.new, c="#c2185b", lw=1.2, label=f"+ 표면온도로 정한 실내온도 보정 ({W}시간 평활) → {t.test_rmse:.2f}")
            a.axvspan(d.index[0], d.index[0] + pd.Timedelta(days=N), color="#257de0", alpha=.08, lw=0)
            a.axvspan(d.index[0] + pd.Timedelta(days=fc.TEST0), d.index[-1], color="#f47230", alpha=.06, lw=0)
            a.set_title(f"{u}호 열류", loc="left", fontsize=11); a.set_ylabel("W/m²"); a.grid(alpha=.25); a.legend(frameon=False, fontsize=8, loc="lower left")
            b = ax[i, 1]; b.plot(d.index, off, c="#c2185b"); b.axhline(0, c="k", lw=.7); b.grid(alpha=.25)
            b.set_title(f"{u}호 실내온도 보정값 (K)", loc="left", fontsize=10)
        ax[-1, 0].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d")); ax[-1, 1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d"))
        fig.suptitle(f"학습 {N}일: 실측 표면온도와 모델 표면온도 차이로 실내온도를 시간별 보정 (검증 기간 열류는 쓰지 않음)", fontsize=12)
        fig.tight_layout(); fig.savefig(OUT / f"fig_flux_train{N}_tsioff.png", dpi=140); plt.close(fig)
