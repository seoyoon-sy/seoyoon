"""두 인자 동시 조절: (실내온도 오프셋 또는 실내 복사온도만 오프셋) x 복도 복사온도 완화 c. 학습 3일·7일.
λ + 복사온도 이동 기본, 조합마다 λ 직접 최적화 (bc_sweep_fine 과 같은 방식). 결과는 bc_combo.csv 에 한 줄씩 덧붙임."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.optimize import minimize_scalar
import explore_params as ep, final_compare as fc, tro_damp as td, bc_sweep_fine as bf
OUT = fc.OUT; F = OUT / "bc_combo.csv"; NS = bf.NS
A = {"ti_off": np.round(np.arange(-1.5, 1.501, 0.25), 2), "tr_off": np.round(np.arange(-2, 2.001, 0.4), 2)}; CS = np.round(np.arange(0, 0.401, 0.05), 2)


def job(a):
    u, k, v, c, Ns = a; rows = []; qm, m = ep.data(u)[2], ep.data(u)[5]; day = np.arange(len(qm)) / 1440
    for N in Ns:
        wi = NS.index(N); p = {**bf.base(u, N), k: float(v), "tro_damp": float(c)}
        l0 = float(td.S0[(td.S0.unit == u) & (td.S0.train_days == N) & (td.S0.case == "tr_shift")].lam.iloc[0]); lo, hi = l0 * .55, l0 * 1.6
        res = minimize_scalar(lambda l: fc.task((u, p, float(l)))[0][wi], bounds=(lo, hi), method="bounded", options=dict(xatol=1e-4))
        lam = float(res.x); q, U = fc.predict(u, p, lam, wi); r = q - qm
        sc = lambda w: float(np.sqrt(np.mean(r[m & w] ** 2)))
        rows.append(dict(unit=u, train_days=N, var=k, value=float(v), c=float(c), lam=lam, edge=bool(min(lam - lo, hi - lam) < 2e-3), U=U,
                         train=sc(ep.data(u)[3][wi]), after=sc(day >= N), d24_27=sc((day >= 3) & (day < 7)), d28=sc(day >= 7)))
    return rows


if __name__ == "__main__":
    fc.prep(); done = set()
    if F.exists():
        D = pd.read_csv(F, dtype={"unit": str}); done = {(r.unit, r["var"], round(r.value, 3), round(r.c, 3), r.train_days) for _, r in D.iterrows()}
    J = [(u, k, float(v), float(c), [N for N in NS if (u, k, round(float(v), 3), round(float(c), 3), N) not in done])
         for u in ep.UNITS for k, G in A.items() for v in G for c in CS]
    J = [j for j in J if j[4]]; print(len(J), "jobs", flush=True)
    with Pool(4) as pool:
        for i, R in enumerate(pool.imap_unordered(job, J)):
            pd.DataFrame(R).to_csv(F, mode="a", header=not F.exists(), index=False)
            if i % 20 == 0: print(i, R[0]["unit"], R[0]["var"], R[0]["value"], R[0]["c"], flush=True)
    print("done", flush=True)
