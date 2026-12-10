"""표면온도 오프셋 수정판: 학습 기간에는 오프셋 0 (학습 맞춤은 기존과 동일하게),
학습 이후만 k * [LP_W(Tsi_실측 - Tsi_모델) - 학습 마지막 하루 평균] 을 더한다. 열류는 쓰지 않음."""
import sys; sys.path.insert(0, "src")
import pickle, numpy as np, pandas as pd
from multiprocessing import Pool
import explore_params as ep, final_compare as fc, tsi_offset as to
from calibrate_cap import parabola
OUT = fc.OUT; N, WI = 3, 0


def offset(u, W, lam, p):
    tr = ep.data(u)[3][WI]; n = len(tr); day = np.arange(n) / 1440; last = (day >= N - 1) & (day < N)
    off = np.zeros(n); after = day >= N
    for _ in range(3):
        _, _, U = ep.sim(u, {**p, "ti_off": off}, lam); d = ep.tsi(u) - ep.LAST["Tsi"]
        k = 1 / (1 - U / ep.LAST["hi_tot"].mean()); g = to.lp(d, W); g = np.where(np.isnan(g), np.nanmean(g), g)
        off = off + np.where(after, k * (g - np.mean(g[last])), 0.0)
    return off


def job(a):
    u, W, mode = a
    s = to.S0[(to.S0.unit == u) & (to.S0.train_days == N) & (to.S0.case == "tr_shift")].iloc[0]
    p = {**ep.DEF, "tr_shift": float(s.value)}; lam = float(s.lam)
    off = offset(u, W, lam, p) if W else np.zeros(len(ep.data(u)[0]))
    q, U = fc.predict(u, {**p, "ti_off": off}, lam, WI)      # 학습 기간 오프셋 0 → λ 는 기존 그대로
    qm, mask = ep.data(u)[2], ep.data(u)[5]; idx = ep.mv.get(u, True)[0].index; day = np.asarray((idx - idx[0]).total_seconds() / 86400)
    sc = lambda w: float(np.sqrt(np.mean((q - qm)[mask & w] ** 2)))
    return dict(unit=u, W=W, lam=lam, U=U, train=sc(ep.data(u)[3][WI]), after3=sc(day >= 3), d24_27=sc((day >= 3) & (day < 7)), d28=sc(day >= 7),
                off_end=float(off[-1440:].mean())), q, off


if __name__ == "__main__":
    fc.prep(); J = [(u, W, 0) for u in ep.UNITS for W in [0, 12, 24, 48]]
    with Pool(4) as pool: R = pool.map(job, J)
    T = pd.DataFrame([r[0] for r in R]); T.to_csv(OUT / "tsi_offset2.csv", index=False); print(T.round(3).to_string(index=False))
    pickle.dump({(j[0], j[1]): (r[1], r[2]) for j, r in zip(J, R)}, open(OUT / "tsi_offset2.pkl", "wb"))
