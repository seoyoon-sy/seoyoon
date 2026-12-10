"""표면온도 확인: 열류로 맞춘 각 경우가 실내 표면온도(Tsi)도 맞추는지. 학습 3일·7일 (첫 창).
경우: 보정 없음(hfm), λ 만, λ + 복사온도 이동, 그리고 그 위에 인자 하나씩 학습이 고른 값 (bc_sweep_fine), 501호 복도 완화.
모델 Tsi = 기본 계산 Tsi + 초기 모드 2개의 Tsi x (열류로 맞춘 계수). 실측 Tsi 는 30분 평균."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from multiprocessing import Pool
import explore_params as ep, final_compare as fc, tro_damp as td, bc_sweep_fine as bf, wall1d as w
OUT = fc.OUT; S0 = td.S0; F = pd.read_csv(OUT / "bc_sweep_fine.csv", dtype={"unit": str}).drop_duplicates(["unit", "train_days", "var", "value"])


def sim_tsi(u, p, lam, wi):
    q0, X, U = ep.sim(u, p, lam); b = ep.LAST; L = ep.build(p, lam); hi, ho = b["hi_tot"].mean(), b["ho_tot"].mean()
    tau, V = w.modes(L, hi, ho); hrb = b["hri"].mean() / p["eps_i"]; z = np.zeros(len(q0))
    MT = np.column_stack([w.simulate(L, z, z, rad="linear", hrb=hrb, T_init=V[:, j], hci=p["hci"], hco=p["hco"], eps_i=p["eps_i"])["Tsi"] for j in (0, 1)])
    qm, tr = ep.data(u)[2], ep.data(u)[3][wi]; x = np.linalg.lstsq(X[tr], (qm - q0)[tr], rcond=None)[0]
    return q0 + X @ x, b["Tsi"] + MT @ x, U


def cases(u, N):
    wi = bf.NS.index(N); s = lambda c: S0[(S0.unit == u) & (S0.train_days == N) & (S0.case == c)].iloc[0]; base = bf.base(u, N)
    C = [("hfm", "보정 없음 (U 역산)", {**ep.DEF}, float(s("hfm").lam)), ("lam", "λ 만", {**ep.DEF}, float(s("lam").lam))]
    g0 = F[(F.unit == u) & (F.train_days == N) & (F["var"] == "ti_off") & np.isclose(F.value, 0)].iloc[0]
    C.append(("tr_shift", "λ + 복사온도 이동", base, float(g0.lam)))
    for k, nm in [("ti_off", "+ 실내온도 오프셋"), ("tr_off", "+ 복사온도만 오프셋"), ("hci", "+ 실내 대류계수"), ("to_off", "+ 복도온도 오프셋"), ("hco", "+ 복도 대류계수"), ("c", "+ 복도 복사온도 완화")]:
        g = F[(F.unit == u) & (F.train_days == N) & (F["var"] == k)]; bt = g.loc[g.train.idxmin()]
        if k == "c" and bt.value == 0: continue
        p = {**base, ("tro_damp" if k == "c" else k): float(bt.value)}; C.append((k, f"{nm} {bt.value:g}", p, float(bt.lam)))
    return [(u, N, wi, *c) for c in C]


def job(a):
    u, N, wi, k, nm, p, lam = a; q, T, U = sim_tsi(u, p, lam, wi); return u, N, k, nm, U, q, T


if __name__ == "__main__":
    fc.prep(); J = [c for u in ep.UNITS for N in bf.NS for c in cases(u, N)]
    with Pool(4) as pool: R = pool.map(job, J)
    rows, daily, Q = [], [], {}
    for u, N, k, nm, U, q, T in R:
        qm, m = ep.data(u)[2], ep.data(u)[5]; Tm = ep.tsi(u); day = np.arange(len(q)) / 1440; tr = ep.data(u)[3][bf.NS.index(N)]
        ok = m & np.isfinite(Tm) & (day >= 180 / 1440)        # 첫 3시간 제외 (열류와 같게)
        rt, rq = T - Tm, q - qm
        f = lambda r, w: float(np.sqrt(np.mean(r[ok & w] ** 2))) if (ok & w).any() else np.nan
        rows.append(dict(unit=u, N=N, case=k, name=nm, U=U, tsi_train=f(rt, tr), tsi_after=f(rt, day >= N), tsi_bias_after=float(np.mean(rt[ok & (day >= N)])),
                         tsi_all=f(rt, day >= 0), q_train=f(rq, tr), q_after=f(rq, day >= N)))
        for d in range(int(day[-1]) + 1):
            w_ = ok & (day >= d) & (day < d + 1)
            if w_.any(): daily.append(dict(unit=u, N=N, case=k, day=d, tsi_bias=float(np.mean(rt[w_])), tsi_rmse=float(np.sqrt(np.mean(rt[w_] ** 2)))))
        Q[f"{u}_{N}_{k}"] = pd.Series(np.where(ok, T, np.nan)).groupby(np.arange(len(T)) // 30).mean().values
        Q[f"{u}_meas"] = pd.Series(np.where(m & np.isfinite(Tm), Tm, np.nan)).groupby(np.arange(len(T)) // 30).mean().values
    T_ = pd.DataFrame(rows); T_.to_csv(OUT / "tsi_check.csv", index=False); pd.DataFrame(daily).to_csv(OUT / "tsi_check_daily.csv", index=False)
    np.savez_compressed(OUT / "tsi_check_q30.npz", **Q); pd.set_option("display.width", 250); print(T_.round(3).to_string(index=False))
