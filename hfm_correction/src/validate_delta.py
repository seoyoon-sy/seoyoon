"""δ(t) 보정의 공정한 기간별 검증: 5·7일 창마다 상수 오차, 초기 모드, δ(t), λ 를 그 창의 실측만으로 처음부터 다시 맞춘다.
(calibrate_delta.py 의 창 U 는 전체 기간에서 맞춘 δ 를 고정한 것이라 검증으로 쓰기에 공정하지 않음)
실행: python src/validate_delta.py    결과: results/delta/validate_windows.csv, validate_summary.csv"""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import calibrate_full as cf
import calibrate_delta as cd
from calibrate_cap import parabola

CONFIGS = [(1, 0.3), (1, 3.0), (3, 0.3), (3, 3.0), (6, 3.0), (None, 0)]   # None = δ 없음 (상수 오차 + 모드만)


def per_lambda(args):
    """λ 하나: 설정·창마다 RMSE 제곱합."""
    unit, lam, R, g, U = args
    d, mask = cf.data(unit); qm = d.q.values; n = len(qm); out = []
    for knot, alpha in CONFIGS:
        B = cd.basis(n, (knot or 24) * 60)
        X = cd.design(R, g, B)
        if knot is None:
            X = X[:, :4]; B = B[:, :0]
        for D in cd.WINS:
            for s in range(0, n - D * 1440 + 1, 1440):
                sl = np.zeros(n, bool); sl[s:s + D * 1440] = True; m = mask & sl
                if m[sl].mean() < 0.5: continue
                keep = B[m].sum(0) > 0 if B.shape[1] else np.zeros(0, bool)      # 창 안에 걸친 매듭만
                Xw = np.column_stack([X[:, :4], X[:, 4:][:, keep]]); Bw = B[:, keep]
                x = cd.solve(Xw, qm - R[0], m, Bw, alpha) if Bw.shape[1] else np.linalg.lstsq(Xw[m], (qm - R[0])[m], rcond=None)[0]
                if not Bw.shape[1]:
                    x[:2] = np.clip(x[:2], -cd.SPEC, cd.SPEC)
                r = (R[0] + Xw @ x - qm)[m]
                out.append(dict(unit=unit, knot=knot or 0, alpha=alpha, days=D, start=d.index[s], lam=lam, U=U, sse=float((r ** 2).sum()), n=int(m.sum())))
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
    W = pd.DataFrame(W); W.to_csv(cd.OUT / "validate_windows.csv", index=False)
    S = W.groupby(["unit", "knot", "alpha", "days"]).agg(n=("U", "size"), U_mean=("U", "mean"), U_min=("U", "min"), U_max=("U", "max"),
                                                          rmse=("rmse", "mean"), edges=("edge", "sum")).reset_index()
    S["range_pct"] = 100 * (S.U_max - S.U_min) / S.U_mean; S.to_csv(cd.OUT / "validate_summary.csv", index=False)
    pd.set_option("display.width", 200); print(S.round(3).to_string(index=False))
