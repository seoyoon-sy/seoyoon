"""학습·검증 분리: 앞 기간에서 구한 상수 보정값(λ, 실내·실외 온도 오프셋)을 뒤 기간에 그대로 써서 열류를 예측.
검증 기간: 측정 7일째부터 끝까지 (6일 0시 이후, 모든 경우에 같음).
학습 기간: 첫 6일 안의 N일 창 (N = 1..6, 시작일 0..6-N 모두).
비교하는 방법 (모두 학습 기간에서만 구함):
  avg   : ISO 9869 평균법 U = Σq / Σ(Ti-To), 예측 q = U (Ti-To)   (정상상태, 동적 모델 없음)
  avg_sim: 평균법 U 가 나오도록 λ 를 역산해 동적 모델로 예측 (λ 를 열류에 맞추지 않음, 초기 모드만 맞춤)
  lam   : 동적 모델 + λ 만 (오프셋 0)
  off   : 동적 모델 + λ + 실내·실외 오프셋 (±0.3 K, 공기 + 복사)
  off_x : (606 만) 실외 오프셋은 같은 날짜 607 학습값을 그대로 쓰고 실내 오프셋과 λ 만 구함 (복도 센서 공유)
  oracle: 검증 기간 자체로 맞춘 off (상수 보정으로 낼 수 있는 최선)
초기 상태 모드 2개는 학습 창이 2일 전에 시작할 때만 함께 맞춤. λ 는 학습 오차 격자 + 포물선, 예측은 이웃 격자 사이 선형 보간.
실행: python src/train_test.py    결과: results/train_test/"""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import calibrate_delta as cd
import make_voltra_delta as mv
from calibrate_cap import parabola

OUT = Path(__file__).resolve().parents[1] / "results/train_test"; OUT.mkdir(parents=True, exist_ok=True)
UNITS = ["607", "606", "501"]; TEST0 = 6.0; S = cd.SPEC


def fit_b(X, y, m, bounded):
    """최소제곱, bounded 열은 ±S 안 (자유 / -S / +S 경우를 모두 풀어 가능한 최소)."""
    import itertools
    best, bx = np.inf, None
    for case in itertools.product(*[(None, -S, S)] * len(bounded)):
        fixed = {j: v for j, v in zip(bounded, case) if v is not None}; free = [j for j in range(X.shape[1]) if j not in fixed]
        x = np.zeros(X.shape[1]); r = y[m].copy()
        for j, v in fixed.items(): x[j] = v; r -= v * X[m, j]
        if free: x[free] = np.linalg.lstsq(X[m][:, free], r, rcond=None)[0]
        if any(abs(x[j]) > S + 1e-9 for j in bounded): continue
        e = float(((X[m] @ x - y[m]) ** 2).sum())
        if e < best: best, bx = e, x
    return bx, best


def predict(R, qm, train, kind, modes, co=None):
    """λ 하나에서 학습 → 전 기간 예측 q, 학습 SSE, (c_i, c_o)."""
    q0, pi, po, m1, m2 = R; y = qm - q0; M = [m1, m2] if modes else []
    if kind == "lam":
        if not M: return q0, float(((q0 - qm)[train] ** 2).sum()), (0.0, 0.0)
        X = np.column_stack(M); x, e = fit_b(X, y, train, []); return q0 + X @ x, e, (0.0, 0.0)
    if kind == "off_x":
        y = y - co * po; X = np.column_stack([pi] + M); x, e = fit_b(X, y, train, [0]); return q0 + co * po + X @ x, e, (x[0], co)
    X = np.column_stack([pi, po] + M); x, e = fit_b(X, y, train, [0, 1]); return q0 + X @ x, e, (x[0], x[1])


def run(u, Rs, qm, train, test, kind, modes, co=None):
    P = [predict(R, qm, train, kind, modes, co) for R in Rs["R"]]
    sse = np.array([p[1] for p in P]); lam, _, edge = parabola(Rs["lam"], sse)
    k = int(np.clip(np.searchsorted(Rs["lam"], lam) - 1, 0, len(Rs["lam"]) - 2)); f = (lam - Rs["lam"][k]) / (Rs["lam"][k + 1] - Rs["lam"][k])
    f = float(np.clip(f, 0, 1)); q = (1 - f) * P[k][0] + f * P[k + 1][0]
    U = (1 - f) * Rs["U"][k] + f * Rs["U"][k + 1]; c = [(1 - f) * P[k][2][j] + f * P[k + 1][2][j] for j in (0, 1)]
    return q, dict(lam=lam, lam_edge=edge, U=U, c_i=c[0], c_o=c[1])


def run_fixed(Rs, qm, train, lam, modes):
    """λ 를 정해 두고 (이웃 격자 선형 보간) 초기 모드만 맞춰 예측."""
    L = Rs["lam"]; edge = bool(lam < L[0] or lam > L[-1]); lam = float(np.clip(lam, L[0], L[-1]))
    k = int(np.clip(np.searchsorted(L, lam) - 1, 0, len(L) - 2)); f = (lam - L[k]) / (L[k + 1] - L[k])
    q = (1 - f) * predict(Rs["R"][k], qm, train, "lam", modes)[0] + f * predict(Rs["R"][k + 1], qm, train, "lam", modes)[0]
    return q, dict(lam=lam, lam_edge=edge, U=(1 - f) * Rs["U"][k] + f * Rs["U"][k + 1], c_i=0.0, c_o=0.0)


def score(q, qm, m):
    r = np.where(m, q - qm, np.nan)
    return dict(rmse=float(np.sqrt(np.nanmean(r ** 2))), rmse_1h=float(np.nanstd(pd.Series(r).rolling(60, center=True, min_periods=30).mean())),
                bias=float(np.nanmean(r)))


if __name__ == "__main__":
    with Pool(4) as p:
        res = p.map(mv.responses, [(u, l, True) for u in UNITS for l in cd.LAMS])
    rows, co607 = [], {}
    for u in UNITS:
        rr = sorted([r for r in res if r[0] == u], key=lambda r: r[1])
        Rs = dict(lam=np.array([r[1] for r in rr]), R=[r[2] for r in rr], U=np.array([r[4] for r in rr]))
        d, mask, _ = mv.get(u, True); qm = d.q.values; n = len(qm); day = np.arange(n) * mv.DT / 86400
        Ti, To = cd.smooth(d.Ti.values), cd.smooth(d.To.values); dT = Ti - To
        test = mask & (day >= TEST0)
        cases = [(N, s0) for N in range(1, 7) for s0 in range(0, 7 - N)] + [("oracle", None), ("all6", None)]
        for N, s0 in cases:
            if N == "oracle": train, modes = test, False
            elif N == "all6": train, modes = mask & (day < TEST0), True
            else: train, modes = mask & (day >= s0) & (day < s0 + N), s0 < 2
            if train.sum() < 600: continue
            kinds = ["off"] if N == "oracle" else ["avg", "avg_sim", "lam", "off"] + (["off_x"] if u == "606" and (N, s0) in co607 else [])
            for kind in kinds:
                if kind == "avg":
                    Ua = qm[train].sum() / dT[train].sum(); q = Ua * dT; info = dict(lam=np.nan, lam_edge=False, U=Ua, c_i=0.0, c_o=0.0)
                elif kind == "avg_sim":
                    Ua = qm[train].sum() / dT[train].sum()
                    q, info = run_fixed(Rs, qm, train, float(np.interp(Ua, Rs["U"], Rs["lam"], left=-1, right=9)), modes)
                    info["U_avg"] = Ua
                else:
                    q, info = run(u, Rs, qm, train, test, kind, modes, co607.get((N, s0)))
                if u == "607" and kind == "off": co607[(N, s0)] = info["c_o"]
                tr, te = score(q, qm, train), score(q, qm, test)
                rows.append(dict(unit=u, N=N, start=s0, kind=kind, **info, train_rmse=tr["rmse"], test_rmse=te["rmse"],
                                 test_rmse_1h=te["rmse_1h"], test_bias=te["bias"]))
        print(u, "done", flush=True)
    T = pd.DataFrame(rows); T.to_csv(OUT / "windows.csv", index=False)
    W = T[T.N.apply(lambda v: isinstance(v, int))]
    A = W.groupby(["unit", "N", "kind"]).agg(n=("U", "size"), U_mean=("U", "mean"), U_min=("U", "min"), U_max=("U", "max"),
                                              test_rmse=("test_rmse", "mean"), test_rmse_max=("test_rmse", "max"),
                                              test_rmse_1h=("test_rmse_1h", "mean"), test_bias=("test_bias", "mean"),
                                              c_i=("c_i", "mean"), c_o=("c_o", "mean")).reset_index()
    A.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 230)
    print(A.round(3).to_string(index=False)); print(T[T.N.isin(["oracle", "all6"])].round(3).to_string(index=False))
