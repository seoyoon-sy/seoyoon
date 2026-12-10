"""열용량 없이 학습 3일 맞춤 오차율 맞추기. 후보 (모두 경계조건/복사·환경온도 범위):
  복사온도 시간 이동 tr_shift, 복사온도 1차 지연 tr_lag (실내 표면들이 천천히 따라옴), 실내 대류계수 hci, 복도 복사온도 완화 c.
1단계: tr_shift x tr_lag, tr_shift x hci (c=0).  2단계: 1단계 최선에 c 추가."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from multiprocessing import Pool
import explore_params as ep, final_compare as fc
from calibrate_cap import parabola
OUT = fc.OUT; S0 = pd.read_csv(OUT / "summary.csv", dtype={"unit": str})
TR = np.arange(-120, 1, 15.); TL = [0, 60, 120, 240, 480]; HC = [1.0, 1.7, 2.5, 3.5]; CC = [0, 0.1, 0.2, 0.3]


def LAM(u):
    l0 = float(S0[(S0.unit == u) & (S0.train_days == 3) & (S0.case == "tr_shift")].lam.iloc[0])
    return tuple(np.round(np.linspace(l0 - .018, l0 + .018, 7), 4))


def P(u, kv):
    To, trm = ep.data(u)[1], ep.data(u)[3][0]; return {**ep.DEF, "tro_ref": float(To[trm].mean()), **kv}


def job(a):
    u, kv = a; L = LAM(u); S = [fc.task((u, P(u, kv), l))[0][0] for l in L]
    lam, sse, edge = parabola(np.array(L), np.array(S)); return dict(unit=u, **kv, lam=lam, sse=sse, edge=edge)


def run(J):
    with Pool(4) as pool: return pd.DataFrame(pool.map(job, J, chunksize=2))


if __name__ == "__main__":
    fc.prep()
    J1 = [(u, dict(tr_shift=t, tr_lag=l, hci=1.7, tro_damp=0.0)) for u in ep.UNITS for t in TR for l in TL] + \
         [(u, dict(tr_shift=t, tr_lag=0, hci=h, tro_damp=0.0)) for u in ep.UNITS for t in TR for h in HC if h != 1.7]
    G1 = run(J1); G1.to_csv(OUT / "nocap_stage1.csv", index=False); print("1단계 완료", flush=True)
    J2 = []
    for u in ep.UNITS:
        b = G1[G1.unit == u].sort_values("sse").iloc[0]
        J2 += [(u, dict(tr_shift=b.tr_shift, tr_lag=b.tr_lag, hci=b.hci, tro_damp=c)) for c in CC[1:]]
    G = pd.concat([G1, run(J2)], ignore_index=True); G.to_csv(OUT / "nocap_grid.csv", index=False); rows = []
    for u in ep.UNITS:
        g = G[G.unit == u]
        for nm, sub in [("λ + 복사온도 이동", g[(g.tr_lag == 0) & (g.hci == 1.7) & (g.tro_damp == 0)]),
                        ("+ 복도 완화", g[(g.tr_lag == 0) & (g.hci == 1.7)]),
                        ("+ 복사온도 지연", g[(g.hci == 1.7) & (g.tro_damp == 0)]),
                        ("+ 대류계수", g[(g.tr_lag == 0) & (g.tro_damp == 0)]), ("전부 (학습 최선)", g)]:
            b = sub.loc[sub.sse.idxmin()]; kv = dict(tr_shift=b.tr_shift, tr_lag=b.tr_lag, hci=b.hci, tro_damp=b.tro_damp)
            q, U = fc.predict(u, P(u, kv), b.lam, 0); qm, tr, m = ep.data(u)[2], ep.data(u)[3][0], ep.data(u)[5]
            day = np.arange(len(q)) / 1440; r = q - qm; sc = lambda w: float(np.sqrt(np.mean(r[m & w] ** 2)))
            rows.append(dict(unit=u, case=nm, **kv, lam=b.lam, U=U, train=sc(tr), train_pct=100 * sc(tr) / qm[tr].mean(),
                             after3=sc(day >= 3), d24_27=sc((day >= 3) & (day < 7)), d28=sc(day >= 7)))
    T = pd.DataFrame(rows); T.to_csv(OUT / "nocap_final.csv", index=False); pd.set_option("display.width", 250); print(T.round(3).to_string(index=False))
