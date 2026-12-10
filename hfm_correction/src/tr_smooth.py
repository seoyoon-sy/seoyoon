"""복사온도 = 공기온도를 τ 로 1차 지연한 뒤 (τ + s) 만큼 앞당김 → 환기 등 짧은 공기온도 출렁임은 걸러지고 가운데 맞춤.
τ 와 s 는 학습 3일로 선택. (열용량 아님: 실내 복사 환경만 바꿈)"""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from multiprocessing import Pool
import explore_params as ep, final_compare as fc, nocap_final as nf
OUT = fc.OUT; TAU = [120, 240, 480, 720, 1440]; SS = [-120, -90, -60, -30, 0]


def run(J):
    with Pool(4) as pool: return pd.DataFrame(pool.map(nf.job, J, chunksize=2))


if __name__ == "__main__":
    fc.prep(); C = [0, .1, .2, .3] if len(sys.argv) > 1 else [0]
    J = [(u, dict(tr_shift=float(-t + s), tr_lag=t, hci=1.7, tro_damp=c)) for u in ep.UNITS for t in TAU for s in SS for c in C]
    G = pd.concat([pd.read_csv(OUT / "nocap_grid.csv", dtype={"unit": str}), run(J)], ignore_index=True)
    G.to_csv(OUT / "nocap_grid2.csv", index=False); rows = []
    for u in ep.UNITS:
        g = G[(G.unit == u) & (G.hci == 1.7)]
        for nm, sub in [("λ + 복사온도 이동", g[(g.tr_lag == 0) & (g.tro_damp == 0)]), ("+ 복사온도 평활", g[g.tro_damp == 0]), ("+ 평활 + 복도 완화", g)]:
            b = sub.loc[sub.sse.idxmin()]; kv = dict(tr_shift=b.tr_shift, tr_lag=b.tr_lag, hci=b.hci, tro_damp=b.tro_damp)
            q, U = fc.predict(u, nf.P(u, kv), b.lam, 0); qm, tr, m = ep.data(u)[2], ep.data(u)[3][0], ep.data(u)[5]
            day = np.arange(len(q)) / 1440; r = q - qm; sc = lambda w: float(np.sqrt(np.mean(r[m & w] ** 2)))
            r1 = pd.Series(np.where(tr & m, r, np.nan)).rolling(60, center=True, min_periods=30).mean()
            rows.append(dict(unit=u, case=nm, **kv, lam=b.lam, U=U, train=sc(tr), train_pct=100 * sc(tr) / qm[tr].mean(),
                             train1h_pct=100 * float(np.sqrt(np.nanmean(r1 ** 2))) / qm[tr].mean(), after3=sc(day >= 3), d24_27=sc((day >= 3) & (day < 7)), d28=sc(day >= 7)))
    T = pd.DataFrame(rows); T.to_csv(OUT / "tr_smooth.csv", index=False); pd.set_option("display.width", 250); print(T.round(3).to_string(index=False))
