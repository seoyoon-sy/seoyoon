"""복도 복사온도 완화 c 촘촘히 (0~0.4, 0.02 간격). λ 는 좁은 범위 7점 포물선, 학습 오차는 예측으로 직접 다시 계산."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from multiprocessing import Pool
import explore_params as ep, final_compare as fc, tro_damp as td
from calibrate_cap import parabola
OUT = fc.OUT; CS = np.round(np.arange(0, 0.401, 0.02), 2)


def job(a):
    u, c = a; l0 = float(td.S0[(td.S0.unit == u) & (td.S0.train_days == 3) & (td.S0.case == "tr_shift")].lam.iloc[0])
    L = np.round(np.linspace(l0 - .006, l0 + .006, 7), 5); S = [fc.task((u, td.P(u, c), l))[0][0] for l in L]
    lam, sse, edge = parabola(L, np.array(S)); q, U = fc.predict(u, td.P(u, c), lam, 0)
    qm, tr, m = ep.data(u)[2], ep.data(u)[3][0], ep.data(u)[5]; day = np.arange(len(q)) / 1440; r = q - qm
    sc = lambda w: float(np.sqrt(np.mean(r[m & w] ** 2)))
    return dict(unit=u, c=c, lam=lam, edge=edge, U=U, sse_grid=min(S), train=sc(tr), after3=sc(day >= 3), d24_27=sc((day >= 3) & (day < 7)), d28=sc(day >= 7))


if __name__ == "__main__":
    fc.prep()
    with Pool(4) as pool: R = pool.map(job, [(u, c) for u in ep.UNITS for c in CS])
    T = pd.DataFrame(R); T.to_csv(OUT / "tro_damp_fine2.csv", index=False); pd.set_option("display.width", 200); print(T.round(4).to_string(index=False))
