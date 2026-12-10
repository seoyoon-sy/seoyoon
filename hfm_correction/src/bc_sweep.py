"""λ + 복사온도 이동 위에 경계조건 하나씩 촘촘히: 실내온도 오프셋, 복도온도 오프셋, 실내 대류계수, 복도 대류계수, 복도 복사온도 완화.
각 값마다 λ 를 학습 3일로 다시 맞추고 (9점 포물선, 넓은 범위), 학습/검증 오차를 직접 계산."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from multiprocessing import Pool
import explore_params as ep, final_compare as fc, tro_damp as td
from calibrate_cap import parabola
OUT = fc.OUT
SW = {"ti_off": np.round(np.arange(-1.5, 1.51, 0.1), 2), "to_off": np.round(np.arange(-2, 2.01, 0.2), 2),
      "hci": np.round(np.arange(0.5, 4.01, 0.25), 2), "hco": np.round(np.arange(2, 10.01, 0.5), 2)}


def job(a):
    u, k, v = a; p = {**td.P(u, 0.0), k: float(v)}
    l0 = float(td.S0[(td.S0.unit == u) & (td.S0.train_days == 3) & (td.S0.case == "tr_shift")].lam.iloc[0])
    L = np.round(np.linspace(l0 * .6, l0 * 1.5, 9), 5); S = [fc.task((u, p, l))[0][0] for l in L]
    lam, sse, edge = parabola(L, np.array(S)); q, U = fc.predict(u, p, lam, 0)
    qm, tr, m = ep.data(u)[2], ep.data(u)[3][0], ep.data(u)[5]; day = np.arange(len(q)) / 1440; r = q - qm
    sc = lambda w: float(np.sqrt(np.mean(r[m & w] ** 2)))
    return dict(unit=u, var=k, value=float(v), lam=lam, edge=edge, U=U, train=sc(tr), after3=sc(day >= 3), d24_27=sc((day >= 3) & (day < 7)), d28=sc(day >= 7))


if __name__ == "__main__":
    fc.prep(); J = [(u, k, v) for u in ep.UNITS for k, G in SW.items() for v in G]
    with Pool(4) as pool: R = pool.map(job, J, chunksize=2)
    T = pd.DataFrame(R); T.to_csv(OUT / "bc_sweep.csv", index=False)
    B = T.loc[T.groupby(["unit", "var"]).train.idxmin()]; pd.set_option("display.width", 200); print(B.round(3).to_string(index=False))
