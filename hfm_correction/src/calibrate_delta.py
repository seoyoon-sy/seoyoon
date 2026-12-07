"""실내 온도 보정 시계열 δ(t) 로 경계조건(센서) 오차를 보정하고 U 를 구한다. 다른 현장에도 쓸 수 있게 Ti, To, q 만 쓴다.

모델:  q모델(t) = q0(t) + c_i·φTi(t) + c_o·φTo(t) + a1·m1(t) + a2·m2(t) + Σ v_k · ψ_k(t)
  c_i, c_o : 실내·실외 온도 센서의 상수 오차 (센서 사양 ±0.3 K 로 묶음)
  v_k      : 실내 유효온도(공기 + 복사)의 시간 변동 보정. 매듭 간격 KNOT 시간의 삼각(선형 보간) 기저.
             평균 0 으로 묶어 U 와 맞바뀌지 않게 하고, 크기에 벌점 α·mean(v²) 을 준다.
  ψ_k      : 기저 k 를 실내 온도(공기와 복사 함께)에 넣었을 때의 열류 응답 (선형 시불변 -> 계단 응답의 합성곱).
λ 는 격자 + 포물선, 나머지는 범위 제한 선형 최소제곱 (국소해 없음).
검증: (1) 하루 간격 5·7일 창 U 가 고른가 (2) 맞춤에 쓰지 않은 실측 Tsi 에서 구한 실내 표면계수와 δ(t) 가 같이 움직이는가.
실행: python src/calibrate_delta.py    결과: results/delta/"""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.signal import fftconvolve
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
import calibrate_full as cf
from calibrate_cap import layers, parabola

OUT = Path(__file__).resolve().parents[1] / "results/delta"; OUT.mkdir(parents=True, exist_ok=True)
LAMS = np.round(np.arange(0.05, 0.1201, 0.0025), 4)
KNOTS = [1, 3, 6, 24]            # 시간
ALPHAS = [0.3, 3.0, 30.0]       # 벌점 (W/m²/K)²
SPEC = 0.3
WINS = [5, 7]


def smooth(x, m=30):
    return pd.Series(x).rolling(m, center=True, min_periods=1).mean().values


def basis(n, knot_min):
    """삼각 기저 (n x K): 매듭마다 1, 이웃 매듭에서 0."""
    kn = np.arange(0, n + knot_min, knot_min); t = np.arange(n)
    B = np.clip(1 - np.abs(t[:, None] - kn[None, :]) / knot_min, 0, None)
    return B[:, B.sum(0) > 0]


def responses(args):
    """λ 하나: q0, φTi(상수), φTo(상수), 모드 2개, 실내 유효온도 계단 응답 g."""
    unit, lam = args
    d, _ = cf.data(unit); Ti, To = smooth(d.Ti.values), smooth(d.To.values); n = len(Ti); z = np.zeros(n)
    L = layers(1.0, lam); b = w.simulate(L, Ti, To); q0 = b["q_in"]
    phi_i = w.simulate(L, Ti + 1, To, Tri=Ti)["q_in"] - q0          # 공기 센서 상수 오차 (복사는 그대로)
    phi_o = w.simulate(L, Ti, To + 1, Tro=To)["q_in"] - q0
    hi, ho = b["hi_tot"].mean(), b["ho_tot"].mean(); tau, V = w.modes(L, hi, ho); hrb = b["hri"].mean() / 0.9
    M = [w.simulate(L, z, z, rad="linear", hrb=hrb, T_init=V[:, j])["q_in"] for j in (0, 1)]
    step = np.ones(n); step[0] = 0.0                                  # 실내 공기 + 복사 함께 +1 K 계단
    g = w.simulate(L, step, z, rad="linear", hrb=hrb, T_init=np.zeros(len(V)))["q_in"]
    return unit, lam, np.vstack([q0, phi_i, phi_o, M[0], M[1]]).astype(np.float64), g, w.u_value(L, hi, ho)


def design(R, g, B):
    """기저 응답 ψ = 입력 변화량 x 계단 응답의 합성곱."""
    dB = np.diff(np.vstack([np.zeros((1, B.shape[1])), B]), axis=0)
    Psi = np.column_stack([fftconvolve(dB[:, k], g)[:len(g)] for k in range(B.shape[1])])
    return np.column_stack([R[1], R[2], R[3], R[4], Psi])


def solve(X, y, mask, B, alpha):
    """[c_i, c_o, a1, a2, v...] 최소제곱. 벌점과 평균 0 조건은 행을 덧붙여서.
    범위가 있는 것은 c_i, c_o 둘뿐이라, 각각 (자유, 하한, 상한) 9가지를 정규방정식으로 모두 풀고 가능한 것 중 최소를 고른다 (BVLS 와 같은 답)."""
    K = B.shape[1]; m = mask.sum(); wgt = B[mask].mean(0); p = X.shape[1]
    A = X[mask] / np.sqrt(m); r = y[mask] / np.sqrt(m)
    G = A.T @ A; h = A.T @ r
    G[4:, 4:] += np.eye(K) * (alpha / K)
    cvec = np.zeros(p); cvec[4:] = wgt / wgt.sum() * 1e3
    G += np.outer(cvec, cvec)
    best, bx = np.inf, None
    for fi in (None, -SPEC, SPEC):
        for fo in (None, -SPEC, SPEC):
            fixed = {j: v for j, v in ((0, fi), (1, fo)) if v is not None}
            free = [j for j in range(p) if j not in fixed]
            x = np.zeros(p)
            for j, v in fixed.items():
                x[j] = v
            hf = h[free] - G[np.ix_(free, list(fixed))] @ np.array(list(fixed.values())) if fixed else h[free]
            x[free] = np.linalg.solve(G[np.ix_(free, free)], hf)
            if abs(x[0]) > SPEC + 1e-9 or abs(x[1]) > SPEC + 1e-9:
                continue
            obj = x @ G @ x - 2 * h @ x
            if obj < best:
                best, bx = obj, x
    return bx


def run(unit, res):
    d, mask = cf.data(unit); qm = d.q.values; n = len(qm)
    rs = sorted([r for r in res if r[0] == unit], key=lambda r: r[1]); Us = np.array([r[4] for r in rs])
    dT = (d.Ti - d.Tsi).values
    hmeas = pd.Series(np.where(np.abs(dT) > 0.5, qm / np.where(dT == 0, np.nan, dT), np.nan)).rolling(60, center=True, min_periods=15).median().values
    rows, wins, series = [], [], {}
    for knot in KNOTS:
        B = basis(n, knot * 60); allfits = {a: [] for a in ALPHAS}
        for (u_, lam, R, g, U) in rs:                     # λ 마다 설계행렬을 한 번 만들고 버림 (메모리)
            X = design(R, g, B)
            for alpha in ALPHAS:
                x = solve(X, qm - R[0], mask, B, alpha); allfits[alpha].append((R[0] + X @ x, x))
            del X
        for alpha in ALPHAS:
            fits = allfits[alpha]
            rm = np.array([np.sqrt(np.mean((q - qm)[mask] ** 2)) for q, _ in fits]); lam, rr, e = parabola(LAMS, rm)
            k = int(np.argmin(rm)); q, x = fits[k]; delta = B @ x[4:]
            rh = pd.Series(np.where(mask, q - qm, np.nan)).rolling(60, center=True, min_periods=30).mean()
            ok = mask & np.isfinite(hmeas)
            corr = np.corrcoef(pd.Series(delta).rolling(60, center=True, min_periods=1).mean()[ok], hmeas[ok])[0, 1]
            sp = {}
            for D in WINS:
                Uw = []
                for s in range(0, n - D * 1440 + 1, 1440):
                    sl = slice(s, s + D * 1440); m = mask[sl]
                    if m.mean() < 0.5: continue
                    lw, _, _ = parabola(LAMS, np.array([((f[0] - qm)[sl][m] ** 2).sum() for f in fits]))
                    Uw.append(np.interp(lw, LAMS, Us)); wins.append(dict(unit=unit, knot=knot, alpha=alpha, days=D, start=d.index[s], U=Uw[-1]))
                sp[D] = 100 * (max(Uw) - min(Uw)) / np.mean(Uw)
            rows.append(dict(unit=unit, knot_h=knot, alpha=alpha, lam=lam, lam_edge=e, U=float(np.interp(lam, LAMS, Us)), rmse=rr,
                             rmse_1h=np.nanstd(rh), c_i=x[0], c_o=x[1], delta_std=delta[mask].std(), delta_min=delta[mask].min(),
                             delta_max=delta[mask].max(), corr_hmeas=corr, range5=sp[5], range7=sp[7]))
            series[f"{knot}_{alpha}"] = np.vstack([q, delta]).astype(np.float32)
            print(f"[{unit}] 매듭 {knot:2d}h α {alpha:5.1f}  λ {lam:.4f} U {rows[-1]['U']:.3f} RMSE {rr:.3f} 1h {np.nanstd(rh):.3f} "
                  f"δ 표준편차 {delta[mask].std():.2f} K  Tsi 상관 {corr:+.2f}  창 U 퍼짐 5일 {sp[5]:.2f} 7일 {sp[7]:.2f} %", flush=True)
    np.savez_compressed(OUT / f"{unit}_series.npz", **series)
    return rows, wins


if __name__ == "__main__":
    units = [a for a in sys.argv[1:]] or ["606", "607", "501"]
    with Pool(4) as p:
        res = p.map(responses, [(u, l) for u in units for l in LAMS])
    rows, wins = [], []
    for u in units:
        r, wn = run(u, res); rows += r; wins += wn
    S = pd.DataFrame(rows); S.to_csv(OUT / "summary.csv", index=False); pd.DataFrame(wins).to_csv(OUT / "windows.csv", index=False)
    pd.set_option("display.width", 250); print(S.round(3).to_string(index=False))
