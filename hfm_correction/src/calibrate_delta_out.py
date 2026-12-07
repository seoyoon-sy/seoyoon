"""실내 δi(t) 에 더해 실외 온도에도 시간 보정 δo(t) 를 넣어 본다.
실내: 매듭 1시간, α 3 (지금까지의 추천 설정).  실외: 매듭 KO 시간 (없음, 6, 24), α_o.
실외 변화는 벽을 지나며 줄고 늦어지므로 매듭을 길게 잡는다. δo 도 평균 0 (U 와 맞바뀌지 않게).
센서 상수 오차 c_i, c_o 는 λ 마다 전체 기간에서 정하고, 창(5·7일)에서는 고정한 채 모드, δi, δo, λ 만 다시 맞춘다.
실행: python src/calibrate_delta_out.py    결과: results/delta_out/"""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.signal import fftconvolve
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
import calibrate_full as cf
import calibrate_delta as cd
from calibrate_cap import layers, parabola

OUT = Path(__file__).resolve().parents[1] / "results/delta_out"; OUT.mkdir(parents=True, exist_ok=True)
KI, AI = 1, 3.0
CONFIGS = [(None, 0.0), (6, 0.03), (6, 0.3), (6, 3.0), (24, 0.03), (24, 0.3), (24, 3.0)]   # (실외 매듭 시간, α_o)


def conv(B, g):
    dB = np.diff(np.vstack([np.zeros((1, B.shape[1])), B]), axis=0)
    return np.column_stack([fftconvolve(dB[:, k], g)[:len(g)] for k in range(B.shape[1])])


def solve(X, y, mask, blocks, cfix=None):
    """X 열: [c_i, c_o, a1, a2, 블록...]. blocks: [(시작 열, B, α)] 마다 벌점 + 평균 0.
    cfix 가 있으면 c 를 고정, 없으면 ±SPEC 범위 (9가지 경우를 모두 풀어 가능한 최소)."""
    m = mask.sum(); A = X[mask] / np.sqrt(m); r = y[mask] / np.sqrt(m); p = X.shape[1]
    G = A.T @ A; h = A.T @ r
    for j0, B, a in blocks:
        K = B.shape[1]; j1 = j0 + K
        G[j0:j1, j0:j1] += np.eye(K) * (a / K)
        wgt = B[mask].mean(0); cv = np.zeros(p); cv[j0:j1] = wgt / max(wgt.sum(), 1e-12) * 1e3; G += np.outer(cv, cv)
    cases = [cfix] if cfix is not None else [(fi, fo) for fi in (None, -cd.SPEC, cd.SPEC) for fo in (None, -cd.SPEC, cd.SPEC)]
    best, bx = np.inf, None
    for fi, fo in cases:
        fixed = {j: v for j, v in ((0, fi), (1, fo)) if v is not None}; free = [j for j in range(p) if j not in fixed]
        x = np.zeros(p)
        for j, v in fixed.items(): x[j] = v
        hf = h[free] - (G[np.ix_(free, list(fixed))] @ np.array(list(fixed.values())) if fixed else 0)
        x[free] = np.linalg.solve(G[np.ix_(free, free)], hf)
        if abs(x[0]) > cd.SPEC + 1e-9 or abs(x[1]) > cd.SPEC + 1e-9: continue
        obj = x @ G @ x - 2 * h @ x
        if obj < best: best, bx = obj, x
    return bx


def per_lambda(args):
    unit, lam = args
    _, _, R, gi, U = cd.responses((unit, lam))
    d, mask = cf.data(unit); qm = d.q.values; n = len(qm); z = np.zeros(n)
    L = layers(1.0, lam); b = w.simulate(L, cd.smooth(d.Ti.values), cd.smooth(d.To.values)); hrb = b["hri"].mean() / 0.9
    tau, V = w.modes(L, b["hi_tot"].mean(), b["ho_tot"].mean())
    step = np.ones(n); step[0] = 0.0
    go = w.simulate(L, z, step, rad="linear", hrb=hrb, T_init=np.zeros(len(V)))["q_in"]       # 실외 공기 + 복사 +1 K 계단
    Bi = cd.basis(n, KI * 60); Pi = conv(Bi, gi); y = qm - R[0]
    full, win = [], []
    for ko, ao in CONFIGS:
        Bo = cd.basis(n, ko * 60) if ko else np.zeros((n, 0)); Po = conv(Bo, go) if ko else np.zeros((n, 0))
        X = np.column_stack([R[1], R[2], R[3], R[4], Pi, Po]); j0 = 4 + Bi.shape[1]
        blocks = [(4, Bi, AI)] + ([(j0, Bo, ao)] if ko else [])
        x = solve(X, y, mask, blocks); q = R[0] + X @ x
        full.append(dict(unit=unit, ko=ko or 0, ao=ao, lam=lam, U=U, sse=float(((q - qm)[mask] ** 2).sum()), n=int(mask.sum()),
                         c_i=x[0], c_o=x[1], q=q.astype(np.float32), di=(Bi @ x[4:j0]).astype(np.float32),
                         do=(Bo @ x[j0:]).astype(np.float32)))
        for D in cd.WINS:
            for s in range(0, n - D * 1440 + 1, 1440):
                sl = np.zeros(n, bool); sl[s:s + D * 1440] = True; m = mask & sl
                if m[sl].mean() < 0.5: continue
                ki = Bi[m].sum(0) > 0; ko_ = Bo[m].sum(0) > 0
                Xw = np.column_stack([X[:, :4], Pi[:, ki], Po[:, ko_]]); Biw, Bow = Bi[:, ki], Bo[:, ko_]
                bl = [(4, Biw, AI)] + ([(4 + Biw.shape[1], Bow, ao)] if Bow.shape[1] else [])
                xw = solve(Xw, y, m, bl, cfix=(x[0], x[1]))
                win.append(dict(unit=unit, ko=ko or 0, ao=ao, days=D, start=d.index[s], lam=lam, U=U,
                                sse=float(((Xw @ xw - y)[m] ** 2).sum()), n=int(m.sum())))
    return full, win


if __name__ == "__main__":
    units = sys.argv[1:] or ["606", "607", "501"]
    with Pool(4) as p:
        res = p.map(per_lambda, [(u, l) for u in units for l in cd.LAMS])
    F = [r for f, _ in res for r in f]; Wr = pd.DataFrame([r for _, wn in res for r in wn])
    rows, series = [], {}
    for u in units:
        d, mask = cf.data(u); qm = d.q.values
        dT = (d.Ti - d.Tsi).values
        hmeas = pd.Series(np.where(np.abs(dT) > 0.5, qm / np.where(dT == 0, np.nan, dT), np.nan)).rolling(60, center=True, min_periods=15).median().values
        for ko, ao in CONFIGS:
            fs = sorted([f for f in F if f["unit"] == u and f["ko"] == (ko or 0) and f["ao"] == ao], key=lambda f: f["lam"])
            lam, sse, e = parabola(cd.LAMS, np.array([f["sse"] for f in fs])); k = int(np.argmin([f["sse"] for f in fs])); f = fs[k]
            rh = pd.Series(np.where(mask, f["q"] - qm, np.nan)).rolling(60, center=True, min_periods=30).mean()
            ok = mask & np.isfinite(hmeas)
            corr = np.corrcoef(pd.Series(f["di"]).rolling(60, center=True, min_periods=1).mean()[ok], hmeas[ok])[0, 1]
            rows.append(dict(unit=u, ko=ko or 0, ao=ao, lam=lam, lam_edge=e, U=float(np.interp(lam, cd.LAMS, [g["U"] for g in fs])),
                             rmse=float(np.sqrt(sse / f["n"])), rmse_1h=float(np.nanstd(rh)), c_i=f["c_i"], c_o=f["c_o"],
                             di_std=float(f["di"][mask].std()), do_std=float(f["do"][mask].std()), corr_hmeas=corr))
            series[f"{u}_{ko or 0}_{ao}"] = np.vstack([f["q"], f["di"], f["do"]])
    S = pd.DataFrame(rows); np.savez_compressed(OUT / "series.npz", **series)
    Ww = []
    for key, g in Wr.groupby(["unit", "ko", "ao", "days", "start"]):
        g = g.sort_values("lam"); lw, sse, e = parabola(g.lam.values, g.sse.values)
        Ww.append(dict(zip(["unit", "ko", "ao", "days", "start"], key), lam=lw, edge=e, U=float(np.interp(lw, g.lam, g.U)), rmse=float(np.sqrt(sse / g.n.iloc[0]))))
    Ww = pd.DataFrame(Ww); Ww.to_csv(OUT / "windows.csv", index=False)
    for D in cd.WINS:
        g = Ww[Ww.days == D].groupby(["unit", "ko", "ao"]).U
        r = (100 * (g.max() - g.min()) / g.mean()).rename(f"range{D}").reset_index()
        S = S.merge(r, on=["unit", "ko", "ao"])
    S.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 220); print(S.round(3).to_string(index=False))
