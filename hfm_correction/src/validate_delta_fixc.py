"""δ(t) 보정의 창별 검증, 센서 상수 오차 고정판.
센서 상수 오차(c_i, c_o)는 측정 내내 같아야 하므로 전체 기간에서 한 번만 정하고, 창마다 초기 모드, δ(t), λ 만 다시 맞춘다.
  δ 있는 설정: results/delta/summary.csv 의 전체 기간 c_i, c_o (최적 λ 에서의 값, 한 숫자)
  δ 없음     : λ 마다 전체 기간에서 맞춘 c_i, c_o (±0.3 K 로 자름)
실행: python src/validate_delta_fixc.py    결과: results/delta/validate_fixc_windows.csv, validate_fixc_summary.csv"""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import calibrate_full as cf
import calibrate_delta as cd
from calibrate_cap import parabola
from validate_delta import CONFIGS

C = pd.read_csv(cd.OUT / "summary.csv")


def solve_free(X, y, mask, B, alpha):
    """[a1, a2, v...] 최소제곱: v 에 벌점과 평균 0 조건."""
    K = B.shape[1]; m = mask.sum(); A = X[mask] / np.sqrt(m); r = y[mask] / np.sqrt(m)
    G = A.T @ A; h = A.T @ r
    if K:
        G[2:, 2:] += np.eye(K) * (alpha / K)
        wgt = B[mask].mean(0); cvec = np.zeros(G.shape[0]); cvec[2:] = wgt / wgt.sum() * 1e3; G += np.outer(cvec, cvec)
    return np.linalg.solve(G, h)


def per_lambda(args):
    unit, lam, R, g, U = args
    d, mask = cf.data(unit); qm = d.q.values; n = len(qm); out = []
    for knot, alpha in CONFIGS:
        B = cd.basis(n, (knot or 24) * 60); X = cd.design(R, g, B)
        if knot is None:
            X = X[:, :4]; B = B[:, :0]
            c = np.linalg.lstsq(X[mask], (qm - R[0])[mask], rcond=None)[0][:2]; c = np.clip(c, -cd.SPEC, cd.SPEC)
        else:
            row = C[(C.unit == int(unit)) & (C.knot_h == knot) & (C.alpha == alpha)].iloc[0]; c = np.array([row.c_i, row.c_o])
        y = qm - R[0] - X[:, :2] @ c
        for D in cd.WINS:
            for s in range(0, n - D * 1440 + 1, 1440):
                sl = np.zeros(n, bool); sl[s:s + D * 1440] = True; m = mask & sl
                if m[sl].mean() < 0.5: continue
                keep = B[m].sum(0) > 0 if B.shape[1] else np.zeros(0, bool)
                Xw = np.column_stack([X[:, 2:4], X[:, 4:][:, keep]]); Bw = B[:, keep]
                x = solve_free(Xw, y, m, Bw, alpha)
                r = (Xw @ x - y)[m]
                out.append(dict(unit=unit, knot=knot or 0, alpha=alpha, days=D, start=d.index[s], lam=lam, U=U,
                                sse=float((r ** 2).sum()), n=int(m.sum()), c_i=c[0], c_o=c[1]))
    return out


if __name__ == "__main__":
    units = sys.argv[1:] or ["606", "607", "501"]
    with Pool(4) as p:
        res = p.map(cd.responses, [(u, l) for u in units for l in cd.LAMS])
        rows = [r for rs in p.map(per_lambda, res) for r in rs]
    G = pd.DataFrame(rows); W = []
    for key, g in G.groupby(["unit", "knot", "alpha", "days", "start"]):
        g = g.sort_values("lam"); lw, sse, e = parabola(g.lam.values, g.sse.values)
        W.append(dict(zip(["unit", "knot", "alpha", "days", "start"], key), lam=lw, edge=e, U=float(np.interp(lw, g.lam, g.U)),
                      rmse=float(np.sqrt(sse / g.n.iloc[0]))))
    W = pd.DataFrame(W); W.to_csv(cd.OUT / "validate_fixc_windows.csv", index=False)
    S = W.groupby(["unit", "knot", "alpha", "days"]).agg(n=("U", "size"), U_mean=("U", "mean"), U_min=("U", "min"), U_max=("U", "max"),
                                                          rmse=("rmse", "mean"), edges=("edge", "sum")).reset_index()
    S["range_pct"] = 100 * (S.U_max - S.U_min) / S.U_mean; S.to_csv(cd.OUT / "validate_fixc_summary.csv", index=False)
    pd.set_option("display.width", 200); print(S.round(3).to_string(index=False))
