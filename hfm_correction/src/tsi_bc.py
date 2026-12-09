"""실내 경계를 실측 표면온도 Tsi 로 두고 λ 만 맞춤 (세 호실, 학습 3일·7일, 검증 8일째부터).
열류계 자체의 표면 온도 센서가 '벽이 실제로 받은 실내 쪽 온도' 이므로, 실내 공기온도 센서 위치·복사온도·대류계수 불확실성을 모두 피함.
결과: results/final/tsi_bc.csv, fig_flux_train3_tsi.png, fig_flux_train7_tsi.png
실행: python src/tsi_bc.py"""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import make_voltra_delta as mv
import explore_params as ep
import final_compare as fc
from calibrate_cap import parabola

P = {**ep.DEF, "tsi_bc": 1.0}


def sse(a):
    u, lam = a; return fc.task((u, P, lam))[0]


if __name__ == "__main__":
    fc.prep()
    for u in ep.UNITS: ep.tsi(u)
    jobs = [(u, l) for u in ep.UNITS for l in fc.LAMS]
    with Pool(4) as pool:
        R = pool.map(sse, jobs)
    S = pd.read_csv(fc.OUT / "summary.csv", dtype={"unit": str}); rows = []; PR = {}
    for u in ep.UNITS:
        E = np.array([r for j, r in zip(jobs, R) if j[0] == u])
        for wi, N in enumerate(fc.TRAINS):
            lam, _, edge = parabola(fc.LAMS, E[:, wi]); q, U = fc.predict(u, P, lam, wi)
            rows.append(dict(unit=u, train_days=N, case="tsi", lam=lam, lam_edge=edge, U=U, **fc.score(q, u, wi)))
            D = pd.read_csv(fc.OUT / f"pred_{u}_train{N}.csv", index_col=0)
            PR[(u, N)] = {"meas": D.meas.values, "hfm": D.hfm.values, "lam": D.lam.values, "tsi": q}
    T = pd.DataFrame(rows); T.to_csv(fc.OUT / "tsi_bc.csv", index=False)
    S2 = pd.concat([S, T]); S2["unit"] = S2.unit.astype(str)
    fc.CNAME["tsi"] = "λ 보정, 실내 경계 = 실측 표면온도"; fc.COL["tsi"] = "#c2185b"
    for N in fc.TRAINS:
        fc.plot_flux(N, PR, S2, ["meas", "hfm", "lam", "tsi"], f"fig_flux_train{N}_tsi.png")
    K = S2[S2.case.isin(["hfm", "lam", "tr_shift", "tsi"])].pivot_table(index=["train_days", "case"], columns="unit", values=["test_rmse", "U"])
    pd.set_option("display.width", 200); print(K.round(3).to_string())
