"""실내 대류계수 hci 를 바꿔 가며 (λ 는 열류로 맞춘 값, bc_sweep_fine) 표면온도 Tsi 가 얼마나 맞는지. 학습 3일·7일.
표면온도는 Tsi ≈ 실내 환경온도 - q / hi 이므로, 열류 q 를 맞춘 상태에서 Tsi 는 실내 표면 열전달계수 hi(= hci + 복사)를 직접 알려준다."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from multiprocessing import Pool
import explore_params as ep, final_compare as fc, bc_sweep_fine as bf, tsi_check as tc
OUT = fc.OUT; F = tc.F


def job(a):
    u, N, v, lam, c = a; wi = bf.NS.index(N); p = {**bf.base(u, N), "hci": float(v)}
    if c: p["tro_damp"] = c
    q, T, U = tc.sim_tsi(u, p, lam, wi); qm, m = ep.data(u)[2], ep.data(u)[5]; Tm = ep.tsi(u); day = np.arange(len(q)) / 1440; tr = ep.data(u)[3][wi]
    ok = m & (day >= 180 / 1440); rt, rq = T - Tm, q - qm; f = lambda r, w: float(np.sqrt(np.mean(r[ok & w] ** 2)))
    return dict(unit=u, N=N, hci=v, c=c, lam=lam, U=U, q_train=f(rq, tr), q_after=f(rq, day >= N), tsi_train=f(rt, tr), tsi_after=f(rt, day >= N),
                tsi_bias_train=float(np.mean(rt[ok & tr])), tsi_bias_after=float(np.mean(rt[ok & (day >= N)])))


if __name__ == "__main__":
    fc.prep(); g = F[F["var"] == "hci"]
    J = [(r.unit, int(r.train_days), float(r.value), float(r.lam), 0.0) for _, r in g.iterrows()]
    with Pool(4) as pool: R = pool.map(job, J)
    T = pd.DataFrame(R).sort_values(["unit", "N", "hci"]); T.to_csv(OUT / "tsi_hci.csv", index=False)
    pd.set_option("display.width", 250)
    for (u, N), h in T.groupby(["unit", "N"]):
        b = h.loc[h.tsi_train.idxmin()]; b0 = h.iloc[(h.hci - 1.7).abs().argmin()]
        print(u, N, f"hci 1.7: Tsi편차 {b0.tsi_bias_train:+.2f}/{b0.tsi_bias_after:+.2f} 열류검증 {b0.q_after:.3f} U {b0.U:.3f} | Tsi 학습최소 hci {b.hci}: Tsi {b.tsi_train:.3f}/{b.tsi_after:.3f} 편차 {b.tsi_bias_after:+.2f} 열류학습 {b.q_train:.3f} 열류검증 {b.q_after:.3f} U {b.U:.3f}")
