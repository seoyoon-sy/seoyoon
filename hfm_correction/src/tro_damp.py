"""복도 쪽 복사온도 완화 시험: Tro = To + c (To_학습평균 - To). 학습 3일로 c, λ 선택."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from multiprocessing import Pool
import explore_params as ep, final_compare as fc
from calibrate_cap import parabola
OUT = fc.OUT; S0 = pd.read_csv(OUT / "summary.csv", dtype={"unit": str}); CS = [float(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [0, .2, .4, .6, .8, 1.0]


def P(u, c):
    s = S0[(S0.unit == u) & (S0.train_days == 3) & (S0.case == "tr_shift")].iloc[0]; To, tr = ep.data(u)[1], ep.data(u)[3][0]
    return {**ep.DEF, "tr_shift": float(s.value), "tro_damp": c, "tro_ref": float(To[tr].mean())}


def job(a):
    u, c = a; S = [fc.task((u, P(u, c), l))[0][0] for l in fc.LAMS]; lam, sse, _ = parabola(fc.LAMS, np.array(S))
    q, U = fc.predict(u, P(u, c), lam, 0); qm, m = ep.data(u)[2], ep.data(u)[5]; day = np.arange(len(q)) / 1440
    sc = lambda w: float(np.sqrt(np.mean((q - qm)[m & w] ** 2)))
    return dict(unit=u, c=c, lam=lam, U=U, train_sse=sse, train=sc(ep.data(u)[3][0]), after3=sc(day >= 3), d24_27=sc((day >= 3) & (day < 7)), d28=sc(day >= 7))


if __name__ == "__main__":
    fc.prep()
    with Pool(4) as pool: R = pool.map(job, [(u, c) for u in ep.UNITS for c in CS])
    T = pd.DataFrame(R); T.to_csv(OUT / ("tro_damp_fine.csv" if len(sys.argv) > 1 else "tro_damp.csv"), index=False); print(T.round(3).to_string(index=False))
