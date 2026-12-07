"""세 방법 비교: 1) 실내 대류계수 시계열  2) 실내 온도 시계열 (+ 실내외 상수 오차)  3) 둘 다.
모두 같은 틀: 매듭 1시간 삼각 기저, 시계열 부분은 평균 0 + 크기 벌점, λ 격자 + 포물선, 입력은 Ti, To, q 만.
대류계수 시계열 δh(t) 는 1차 근사로 넣는다: 실내 표면 열류 변화 = δh·(Ti - Tsi모델) = hi_tot · (유효 온도 변화).
  -> 대류계수 기저 k 의 응답 = (B_k · s) 를 실내 유효온도 입력으로 넣은 응답, s = (Ti - Tsi모델)/hi_tot.
  맞춘 뒤 비선형 모델에 hci(t) = 1.7 + δh(t) 를 그대로 넣어 근사가 맞는지 확인한다.
벌점: 온도 α (W/m²/K)², 대류계수 α_h = α · mean(s)² (같은 열류 변화에 같은 벌점).
창 검증: 상수 오차는 전체 기간 최적 λ 의 값으로 고정, 창마다 모드, 시계열, λ 를 다시 맞춘다.
실행: python src/compare_methods.py    결과: results/methods/"""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
import calibrate_full as cf
import calibrate_delta as cd
from calibrate_delta_out import conv, solve
from calibrate_cap import layers, parabola

OUT = Path(__file__).resolve().parents[1] / "results/methods"; OUT.mkdir(parents=True, exist_ok=True)
KNOT = 1
ALPHAS = [0.3, 3.0]
METHODS = ["1_대류계수", "2_온도", "3_둘다"]


def build(unit, lam):
    _, _, R, g, U = cd.responses((unit, lam))
    d, mask = cf.data(unit); n = len(d)
    Ti, To = cd.smooth(d.Ti.values), cd.smooth(d.To.values)
    b = w.simulate(layers(1.0, lam), Ti, To); s = (Ti - b["Tsi"]) / b["hi_tot"]
    B = cd.basis(n, KNOT * 60)
    return d, mask, R, U, B, conv(B, g), conv(B * s[:, None], g), s


def cols(method, R, PT, PH):
    """열 순서: [c_i, c_o, a1, a2, 블록...]. 대류계수만 쓰는 1번은 상수 오차를 0 으로 고정."""
    blocks = {"1_대류계수": [PH], "2_온도": [PT], "3_둘다": [PT, PH]}[method]
    return np.column_stack([R[1], R[2], R[3], R[4], *blocks])


def blocks_of(method, B, alpha, sbar):
    K = B.shape[1]; out = []; j = 4
    for kind in {"1_대류계수": "h", "2_온도": "T", "3_둘다": "Th"}[method]:
        out.append((j, B, alpha if kind == "T" else alpha * sbar ** 2)); j += K
    return out


def fit(method, X, y, mask, B, alpha, sbar, cfix=None):
    if method == "1_대류계수":
        cfix = (0.0, 0.0)
    return solve(X, y, mask, blocks_of(method, B, alpha, sbar), cfix=cfix)


def full_task(args):
    unit, lam = args
    d, mask, R, U, B, PT, PH, s = build(unit, lam); qm = d.q.values; y = qm - R[0]; sbar = s[mask].mean(); out = []
    for m in METHODS:
        X = cols(m, R, PT, PH)
        for a in ALPHAS:
            x = fit(m, X, y, mask, B, a, sbar); q = R[0] + X @ x
            out.append(dict(unit=unit, method=m, alpha=a, lam=lam, U=U, sse=float(((q - qm)[mask] ** 2).sum()), n=int(mask.sum()),
                            c_i=x[0], c_o=x[1], x=x.astype(np.float32), q=q.astype(np.float32)))
    return out


def win_task(args):
    unit, lam, C = args
    d, mask, R, U, B, PT, PH, s = build(unit, lam); qm = d.q.values; y = qm - R[0]; sbar = s[mask].mean(); n = len(qm); out = []
    for m in METHODS:
        X = cols(m, R, PT, PH); K = B.shape[1]; nb = X.shape[1] - 4
        for a in ALPHAS:
            c = C[(unit, m, a)]
            for D in cd.WINS:
                for st in range(0, n - D * 1440 + 1, 1440):
                    sl = np.zeros(n, bool); sl[st:st + D * 1440] = True; mk = mask & sl
                    if mk[sl].mean() < 0.5: continue
                    keep = B[mk].sum(0) > 0; kk = np.r_[np.ones(4, bool), np.tile(keep, nb // K)]
                    Xw = X[:, kk]; Bw = B[:, keep]
                    x = fit(m, Xw, y, mk, Bw, a, sbar, cfix=c)
                    out.append(dict(unit=unit, method=m, alpha=a, days=D, start=d.index[st], lam=lam, U=U,
                                    sse=float(((Xw @ x - y)[mk] ** 2).sum()), n=int(mk.sum())))
    return out


if __name__ == "__main__":
    units = sys.argv[1:] or ["606", "607", "501"]
    with Pool(4) as p:
        F = [r for rs in p.map(full_task, [(u, l) for u in units for l in cd.LAMS]) for r in rs]
    rows, C, best = [], {}, {}
    for u in units:
        d, mask = cf.data(u); qm = d.q.values
        for m in METHODS:
            for a in ALPHAS:
                fs = sorted([f for f in F if f["unit"] == u and f["method"] == m and f["alpha"] == a], key=lambda f: f["lam"])
                sse = np.array([f["sse"] for f in fs]); lam, ss, e = parabola(cd.LAMS, sse); f = fs[int(np.argmin(sse))]
                rh = pd.Series(np.where(mask, f["q"] - qm, np.nan)).rolling(60, center=True, min_periods=30).mean()
                C[(u, m, a)] = (float(f["c_i"]), float(f["c_o"])); best[(u, m, a)] = f
                rows.append(dict(unit=u, method=m, alpha=a, lam=lam, lam_edge=e, U=float(np.interp(lam, cd.LAMS, [g["U"] for g in fs])),
                                 rmse=float(np.sqrt(ss / f["n"])), rmse_1h=float(np.nanstd(rh)), c_i=f["c_i"], c_o=f["c_o"], lam_grid=f["lam"]))
    del F
    # 1차 근사 확인: 대류계수 방법의 δh(t) 를 비선형 모델에 그대로 넣는다
    for r in rows:
        if r["method"] == "1_대류계수":
            u, a = r["unit"], r["alpha"]; f = best[(u, r["method"], a)]
            d, mask, R, U, B, PT, PH, s = build(u, f["lam"]); qm = d.q.values
            dh = B @ f["x"][4:].astype(float); hci = np.clip(1.7 + dh, 0.05, None)
            # 모드 2개는 선형 맞춤 값 그대로 더한다
            qn = w.simulate(layers(1.0, f["lam"]), cd.smooth(d.Ti.values), cd.smooth(d.To.values), hci=hci)["q_in"] + R[3] * f["x"][2] + R[4] * f["x"][3]
            r.update(dh_std=float(dh[mask].std()), dh_min=float(dh.min()), dh_max=float(dh.max()),
                     rmse_nonlinear=float(np.sqrt(np.mean((qn - qm)[mask] ** 2))))
        elif r["method"] == "2_온도":
            f = best[(r["unit"], r["method"], r["alpha"])]; d, mask = cf.data(r["unit"]); B = cd.basis(len(d), KNOT * 60)
            r.update(dT_std=float((B @ f["x"][4:].astype(float))[mask].std()))
    S = pd.DataFrame(rows)
    with Pool(4) as p:
        Wr = pd.DataFrame([r for rs in p.map(win_task, [(u, l, C) for u in units for l in cd.LAMS]) for r in rs])
    Ww = []
    for key, g in Wr.groupby(["unit", "method", "alpha", "days", "start"]):
        g = g.sort_values("lam"); lw, ss, e = parabola(g.lam.values, g.sse.values)
        Ww.append(dict(zip(["unit", "method", "alpha", "days", "start"], key), lam=lw, edge=e, U=float(np.interp(lw, g.lam, g.U)), rmse=float(np.sqrt(ss / g.n.iloc[0]))))
    Ww = pd.DataFrame(Ww); Ww.to_csv(OUT / "windows.csv", index=False)
    for D in cd.WINS:
        g = Ww[Ww.days == D].groupby(["unit", "method", "alpha"]).U
        S = S.merge((100 * (g.max() - g.min()) / g.mean()).rename(f"range{D}").reset_index(), on=["unit", "method", "alpha"])
    S.to_csv(OUT / "summary.csv", index=False)
    np.savez_compressed(OUT / "series.npz", **{f"{u}_{m}_{a}": np.vstack([f["q"]]) for (u, m, a), f in best.items()})
    pd.set_option("display.width", 250); print(S.drop(columns=["lam_grid"]).round(3).to_string(index=False))
