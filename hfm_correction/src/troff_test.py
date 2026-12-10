"""시험: 실측 열류와 (실내 공기 - 표면) 온도차를 회귀하면 평균 비율은 약 8 W/m²K (= 표면 열전달계수, ISO 7.7 근처)인데
변동 기울기는 약 5 이고 상수항이 3.5~6.7 W/m² 남음 → 실내 환경온도가 공기온도보다 일정하게 높음 (바닥 난방 복사).
그래서 실내 대류계수를 올리는 대신 실내 복사온도 오프셋 tr_off 로 표면온도를 맞추면 열류도 같이 맞는지 본다.
hci x tr_off 격자 (복사온도 이동 = 호실 값), λ 는 열류로 (Brent). 기준: 실내 경계 = 실측 표면온도 (tsi_bc) 일 때의 U."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, itertools
from multiprocessing import Pool
from scipy.optimize import minimize_scalar
import explore_params as ep, final_compare as fc, joint_fit as jf, bc_sweep_fine as bf
_P = jf.P
def ev2(a):
    u, N, x, to = a; jf.P = lambda u, N, x: {**_P(u, N, x), "tr_off": to}; r = jf.ev((u, N, x)); r["tr_off"] = to; return r
def bc(a):
    u, N = a; wi = bf.NS.index(N); p = {**ep.DEF, "tsi_bc": 1.0}
    res = minimize_scalar(lambda l: fc.task((u, p, float(l)))[0][wi], bounds=(0.03, 0.2), method="bounded", options=dict(xatol=1e-4))
    q0, X, U = ep.sim(u, p, float(res.x)); qm, trs = ep.data(u)[2], ep.data(u)[3]; q, _ = ep.fitw(q0, X, qm, trs[wi]); m = ep.data(u)[5]
    day = np.arange(len(q)) / 1440; ok = m & (day >= 180 / 1440); r = q - qm
    return dict(unit=u, N=N, lam=float(res.x), U=U, q_train=float(np.sqrt(np.mean(r[ok & trs[wi]] ** 2))), q_after=float(np.sqrt(np.mean(r[ok & (day >= N)] ** 2))))
if __name__ == "__main__":
    fc.prep(); u = sys.argv[1] if len(sys.argv) > 1 else "607"; sh = jf.SHIFT0[u]
    with Pool(2) as pool:
        B = pd.DataFrame(pool.map(bc, [(v, N) for v in ep.UNITS for N in bf.NS])); B.to_csv(fc.OUT / "tsi_bc_U.csv", index=False)
        print("실내 경계 = 실측 표면온도:\n", B.round(3).to_string(index=False), flush=True)
        J = [(u, 3, dict(hci=h, tr_shift=sh, c=0.0, ti_off=0.0, to_off=0.0), to) for h, to in itertools.product([1.7, 2.0, 2.5], [0, 0.3, 0.5, 0.7, 0.9])]
        T = pd.DataFrame(pool.map(ev2, J))
    T.to_csv(fc.OUT / f"troff_test_{u}.csv", index=False); pd.set_option("display.width", 200)
    print(T[["hci", "tr_off", "lam", "U", "J", "q_train", "q_after", "tsi_train", "tsi_after", "tsi_bias_after"]].round(3).to_string(index=False))
