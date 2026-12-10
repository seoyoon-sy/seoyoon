"""초기 상태(정상상태 시작) 영향 확인: 예열(첫날 입력 반복) 유무에 따른 학습 3일 결과와 첫날 표면온도 차이."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from multiprocessing import Pool
import explore_params as ep, final_compare as fc
from calibrate_cap import parabola
OUT = fc.OUT; S0 = pd.read_csv(OUT / "summary.csv", dtype={"unit": str})


def job(a):
    u, spin = a; s = S0[(S0.unit == u) & (S0.train_days == 3) & (S0.case == "tr_shift")].iloc[0]
    p = {**ep.DEF, "tr_shift": float(s.value), "spin": spin}
    S = [fc.task((u, p, l))[0][0] for l in fc.LAMS]; lam, _, _ = parabola(fc.LAMS, np.array(S))
    q0, X, U = ep.sim(u, p, lam); Tm = ep.LAST["Tsi"]; qm, tr, mask = ep.data(u)[2], ep.data(u)[3][0], ep.data(u)[5]
    q, _ = ep.fitw(q0, X, qm, tr); amp = np.linalg.lstsq(X[tr], (qm - q0)[tr], rcond=None)[0]
    day = np.arange(len(q)) / 1440; sc = lambda w: float(np.sqrt(np.mean((q - qm)[mask & w] ** 2)))
    dT = ep.tsi(u) - Tm; ds = lambda w: float(np.mean(dT[w]))
    return dict(unit=u, spin=spin, lam=lam, U=U, train=sc(tr), after3=sc(day >= 3), d28=sc(day >= 7),
                raw_day1=float(np.sqrt(np.mean((q0 - qm)[(day < 1) & mask] ** 2))), mode_amp=float(np.abs(amp).sum()),
                dTsi_0_6h=ds(day < .25), dTsi_day1=ds(day < 1), dTsi_day2=ds((day >= 1) & (day < 2)), dTsi_day3=ds((day >= 2) & (day < 3)))


if __name__ == "__main__":
    fc.prep()
    with Pool(4) as pool: R = pool.map(job, [(u, s) for u in ep.UNITS for s in (0, 3)])
    T = pd.DataFrame(R); T.to_csv(OUT / "spinup.csv", index=False); pd.set_option("display.width", 220); print(T.round(3).to_string(index=False))
