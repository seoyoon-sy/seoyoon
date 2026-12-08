"""상수 보정 비교: 온도 오프셋 vs 대류계수 vs 방사율 (모두 시간에 따라 안 바뀌는 상수), 촘촘한 1차원 훑기.
입력: Ti, To 튀는 값 보정 + 30분 평균 (VOLTRA 파일과 같음). λ 는 격자 + 포물선, 초기 모드 2개는 늘 함께 맞춤.
설정마다 두 가지: (가) 그 상수만  (나) 그 상수 + 실내외 온도 오프셋 (±0.3 K, 공기 + 복사)
훑는 것: 실내 방사율 ε_i, 실외 방사율 ε_o, 실내 대류계수 hci, 실외 대류계수 hco (하나를 훑을 때 나머지는 기본값 0.9, 0.9, 1.7, 4.2)
U 는 그 설정의 평균 표면 열전달계수(대류 + 복사)로 계산. 비교는 첫 24시간 제외.
실행: python src/sweep_constants.py [세대 ...]   결과: results/sweep_constants/"""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
import calibrate_delta as cd
import make_voltra_delta as mv
from calibrate_delta_out import solve
from calibrate_cap import layers, parabola

OUT = Path(__file__).resolve().parents[1] / "results/sweep_constants"; OUT.mkdir(parents=True, exist_ok=True)
LAMS = np.round(np.arange(0.045, 0.1151, 0.005), 4)
DEF = dict(eps_i=0.9, eps_o=0.9, hci=1.7, hco=4.2)
SWEEP = {"eps_i": np.round(np.arange(0.1, 1.001, 0.05), 2), "eps_o": np.round(np.arange(0.1, 1.001, 0.1), 2),
         "hci": [0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.7, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0],
         "hco": [1.0, 1.5, 2.0, 3.0, 4.2, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0]}
_D = {}


def data(u):
    if u not in _D:
        d, mask, _ = mv.get(u, True); n = len(d)
        _D[u] = (cd.smooth(d.Ti.values), cd.smooth(d.To.values), d.q.values, mask, mask & (np.arange(n) >= 1440))
    return _D[u]


def task(args):
    u, par, val, lam = args
    Ti, To, qm, mask, comp = data(u); n = len(Ti); z = np.zeros(n); p = dict(DEF); p[par] = val
    L = layers(1.0, lam); kw = dict(hci=p["hci"], hco=p["hco"], eps_i=p["eps_i"], eps_o=p["eps_o"])
    b = w.simulate(L, Ti, To, **kw); q0 = b["q_in"]; hi, ho = b["hi_tot"].mean(), b["ho_tot"].mean()
    tau, V = w.modes(L, hi, ho); hrb = b["hri"].mean() / p["eps_i"]
    M = [w.simulate(L, z, z, rad="linear", hrb=hrb, T_init=V[:, j], hci=p["hci"], hco=p["hco"], eps_i=p["eps_i"], eps_o=p["eps_o"])["q_in"] for j in (0, 1)]
    phi_i = w.simulate(L, Ti + 1, To, **kw)["q_in"] - q0; phi_o = w.simulate(L, Ti, To + 1, **kw)["q_in"] - q0
    y = qm - q0; out = []
    for off in (False, True):
        X = np.column_stack([phi_i, phi_o, M[0], M[1]]) if off else np.column_stack([M[0], M[1]])
        x = solve(X, y, mask, []) if off else np.linalg.lstsq(X[mask], y[mask], rcond=None)[0]
        q = q0 + X @ x; r = q - qm
        out.append(dict(unit=u, par=par, val=val, offset=off, lam=lam, U=w.u_value(L, hi, ho), sse=float((r[mask] ** 2).sum()),
                        c_i=float(x[0]) if off else 0.0, c_o=float(x[1]) if off else 0.0, q=q.astype(np.float32)))
    return out


if __name__ == "__main__":
    units = sys.argv[1:] or ["607", "501", "606"]
    jobs = [(u, "eps_i", 0.9, l) for u in units for l in LAMS]                     # 기본값 (모든 훑기가 공유)
    jobs += [(u, par, v, l) for u in units for par, vs in SWEEP.items() for v in vs for l in LAMS if not (DEF[par] == v)]
    with Pool(4) as pool:
        res = [r for rs in pool.imap_unordered(task, jobs, chunksize=4) for r in rs]
    G = pd.DataFrame(res); rows = []
    for (u, par, val, off), g in G.groupby(["unit", "par", "val", "offset"]):
        g = g.sort_values("lam"); lam, sse, e = parabola(g.lam.values, g.sse.values); k = int(np.argmin(g.sse.values)); q = g.q.iloc[k]
        Ti, To, qm, mask, comp = data(u); r = q - qm
        h = np.nanstd(pd.Series(np.where(comp, r, np.nan)).rolling(60, center=True, min_periods=30).mean())
        rows.append(dict(unit=u, par=par, val=val, offset=off, lam=lam, lam_edge=e, U=float(np.interp(lam, g.lam, g.U)),
                         rmse=float(np.sqrt(np.mean(r[comp] ** 2))), rmse_1h=float(h), c_i=g.c_i.iloc[k], c_o=g.c_o.iloc[k]))
    S = pd.DataFrame(rows)
    base = S[(S.par == "eps_i") & (S.val == 0.9)]                                  # 기본값 행을 다른 훑기에도 붙임
    for par in ["eps_o", "hci", "hco"]:
        S = pd.concat([S, base.assign(par=par, val=DEF[par])])
    S = S.sort_values(["unit", "par", "offset", "val"]); S.to_csv(OUT / "summary.csv", index=False)
    best = S.loc[S.groupby(["unit", "par", "offset"]).rmse.idxmin()] if False else S.sort_values("rmse").groupby(["unit", "par", "offset"]).head(1)
    best.sort_values(["unit", "offset", "rmse"]).to_csv(OUT / "best.csv", index=False)
    pd.set_option("display.width", 220); print(best.sort_values(["unit", "offset", "rmse"]).round(4).to_string(index=False))
