"""경계조건 아주 촘촘히 + 복도 복사온도 완화, 학습 3일과 7일 모두.
기본: λ + 복사온도 이동 (607 -90분, 606 -75분, 501 -45분). 그 위에 인자 하나씩.
값마다 λ 를 학습 구간 SSE 최소로 직접 찾음 (Brent, 허용오차 1e-4; 포물선 보간 안 씀).
실내: ti_off(공기+복사), tr_off(복사만), hci(대류계수)   복도: to_off, hco, c(복도 복사온도 완화, 기준 = 그 학습 구간 복도 평균)
결과는 한 줄씩 바로 bc_sweep_fine.csv 에 덧붙임 (중간에 끊겨도 남음, 다시 돌리면 이어서)."""
import sys, os; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.optimize import minimize_scalar
import explore_params as ep, final_compare as fc, tro_damp as td
OUT = fc.OUT; F = OUT / "bc_sweep_fine.csv"; NS = [3, 7]
SW = {"ti_off": np.round(np.arange(-1.5, 1.501, 0.1), 3), "tr_off": np.round(np.arange(-2, 2.001, 0.2), 2),
      "hci": np.round(np.r_[0.3, np.arange(0.5, 4.001, 0.25)], 2), "to_off": np.round(np.arange(-2, 2.001, 0.2), 2),
      "hco": np.round(np.arange(2, 12.001, 0.5), 2), "c": np.round(np.arange(0, 0.601, 0.04), 2)}
# 처음엔 0.05 K 간격으로 시작했으나 607호에서 0.05 와 0.1 간격 곡선이 같은 모양 (매끈, 단조) → 0.1 K 급 간격으로 충분


def base(u, N):
    To, tr = ep.data(u)[1], ep.data(u)[3][NS.index(N)]
    return {**td.P(u, 0.0), "tro_ref": float(To[tr].mean())}


def job(a):
    u, k, v, Ns = a; rows = []
    qm, m = ep.data(u)[2], ep.data(u)[5]; day = np.arange(len(qm)) / 1440
    for N in Ns:
        wi = NS.index(N); p = base(u, N)
        if k == "c": p["tro_damp"] = float(v)
        else: p[k] = float(v)
        l0 = float(td.S0[(td.S0.unit == u) & (td.S0.train_days == N) & (td.S0.case == "tr_shift")].lam.iloc[0]); lo, hi = l0 * .55, l0 * 1.6
        res = minimize_scalar(lambda l: fc.task((u, p, float(l)))[0][wi], bounds=(lo, hi), method="bounded", options=dict(xatol=1e-4))
        lam = float(res.x); q, U = fc.predict(u, p, lam, wi); r = q - qm
        sc = lambda w: float(np.sqrt(np.mean(r[m & w] ** 2))) if (m & w).any() else np.nan
        rows.append(dict(unit=u, train_days=N, var=k, value=float(v), lam=lam, edge=bool(min(lam - lo, hi - lam) < 2e-3), nfev=res.nfev, U=U,
                         train=sc(ep.data(u)[3][wi]), after=sc(day >= N), d24_27=sc((day >= 3) & (day < 7)), d28=sc(day >= 7)))
    return rows


if __name__ == "__main__":
    fc.prep(); done = set()
    if F.exists():
        D = pd.read_csv(F, dtype={"unit": str}); done = {(r.unit, r["var"], round(r.value, 3), r.train_days) for _, r in D.iterrows()}
    J = []
    for u in ep.UNITS:
        for k, G in SW.items():
            for v in G:
                Ns = [N for N in NS if (u, k, round(float(v), 3), N) not in done]
                if Ns: J.append((u, k, float(v), Ns))
    print(len(J), "jobs", flush=True)
    with Pool(4) as pool:
        for i, R in enumerate(pool.imap_unordered(job, J)):
            pd.DataFrame(R).to_csv(F, mode="a", header=not F.exists(), index=False)
            if i % 20 == 0: print(i, R[0]["unit"], R[0]["var"], R[0]["value"], flush=True)
    print("done", flush=True)
