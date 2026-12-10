"""학습 3일 맞춤 오차율을 호실끼리 비슷하게: 복사온도 이동 + 안쪽 열용량 + 복도 복사온도 완화를 함께 학습으로 선택."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from multiprocessing import Pool
import explore_params as ep, final_compare as fc
from calibrate_cap import parabola
OUT = fc.OUT; S0 = pd.read_csv(OUT / "summary.csv", dtype={"unit": str})
CAP = [0.45, 0.55, 0.7, 0.85, 1.0]; CC = [0, 0.1, 0.2, 0.3]


def grid(u):
    s = S0[(S0.unit == u) & (S0.train_days == 3) & (S0.case == "tr_cap")].iloc[0]; t0 = float(s.value); l0 = float(s.lam)
    TR = [t for t in np.arange(t0 - 30, t0 + 31, 15) if t <= 0]; LAM = np.round(np.linspace(l0 - .015, l0 + .015, 7), 4)
    return [(u, tr, cap, c, tuple(LAM)) for tr in TR for cap in CAP for c in CC]


def P(u, tr, cap, c):
    To, trm = ep.data(u)[1], ep.data(u)[3][0]
    return {**ep.DEF, "tr_shift": tr, "cap_in": cap, "tro_damp": c, "tro_ref": float(To[trm].mean())}


def job(a):
    u, tr, cap, c, LAM = a; S = [fc.task((u, P(u, tr, cap, c), l))[0][0] for l in LAM]
    lam, sse, edge = parabola(np.array(LAM), np.array(S)); return dict(unit=u, tr_shift=tr, cap_in=cap, c=c, lam=lam, sse=sse, edge=edge)


if __name__ == "__main__":
    fc.prep(); J = [g for u in ep.UNITS for g in grid(u)]
    with Pool(4) as pool: R = pool.map(job, J, chunksize=2)
    G = pd.DataFrame(R); G.to_csv(OUT / "combo_grid.csv", index=False); rows = []
    for u in ep.UNITS:
        for nm, sub in [("이동+열용량+복도완화", G[G.unit == u]), ("이동+열용량", G[(G.unit == u) & (G.c == 0)]), ("이동+복도완화", G[(G.unit == u) & (G.cap_in == 1.0)])]:
            b = sub.loc[sub.sse.idxmin()]; q, U = fc.predict(u, P(u, b.tr_shift, b.cap_in, b.c), b.lam, 0)
            qm, tr, m = ep.data(u)[2], ep.data(u)[3][0], ep.data(u)[5]; day = np.arange(len(q)) / 1440; r = q - qm
            sc = lambda w: float(np.sqrt(np.mean(r[m & w] ** 2)))
            rows.append(dict(unit=u, case=nm, tr_shift=b.tr_shift, cap_in=b.cap_in, c=b.c, lam=b.lam, U=U, train=sc(tr), train_pct=100 * sc(tr) / qm[tr].mean(),
                             after3=sc(day >= 3), d24_27=sc((day >= 3) & (day < 7)), d28=sc(day >= 7)))
    T = pd.DataFrame(rows); T.to_csv(OUT / "combo_final.csv", index=False); pd.set_option("display.width", 220); print(T.round(3).to_string(index=False))
