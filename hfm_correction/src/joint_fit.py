"""호실마다 경계조건을 자유롭게 (열류 + 표면온도 동시에 맞춤). 학습 3일·7일 첫 창.
조절 인자: 실내 대류계수 hci, 복사온도 시간 이동, 복도 복사온도 완화 c, 실내온도 오프셋, 실내 복사온도 오프셋 tr_off (+ λ).
tr_off 추가 이유: 실측 열류 ~ (공기 - 표면) 회귀에서 상수항이 크게 남음 = 바닥 난방으로 실내 복사온도가 공기보다 늘 높음.
607호 시험(troff_test)에서 hci 1.7 + tr_off 0.3 이면 열류 검증 0.396 그대로, 표면온도 검증 0.287 -> 0.078 K, U 0.619 -> 0.609
(실측 표면온도를 경계로 준 U 0.606 쪽으로 감).
복도온도 오프셋은 뺌: 첫 실행(joint_fit_tooff_free*)에서 +1 K 끝값을 골랐는데 검증 열류는 그대로이고 U 만 7 % 올라감
(복도온도를 1 K 올리면 온도차가 줄어 λ 가 그만큼 커지는 맞바꿈일 뿐, 데이터로 구분 안 됨) → 실측 복도온도를 그대로 씀.
λ 는 열류로 (Brent), 나머지는 학습 구간 목적함수 J = 열류 MSE + (7.7 x 표면온도)^2 MSE 최소로 좌표 하강 (한 인자씩 격자, 바뀌지 않을 때까지).
7.7 W/m²K = ISO 6946 실내 표면 열전달계수 (Rsi 0.13): 표면온도 0.1 K 오차 = 열류 0.77 W/m² 오차로 환산.
결과: joint_fit_evals.csv (모든 평가), joint_fit.csv (호실·학습일별 최종)."""
import sys, os; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.optimize import minimize_scalar
import explore_params as ep, final_compare as fc, tro_damp as td, bc_sweep_fine as bf, tsi_check as tc
OUT = fc.OUT; W = 7.7
# 표면온도 허용 오차 (센서 정확도 ±0.1~0.2 K): 학습 표면온도 RMSE 가 TOL 아래면 벌점 없음 → 그 안에서는 열류가 고름.
# TOL = 0 이면 처음 방식 (결과 joint_fit_strict*: 501호에서 표면온도 0.003 K 차이 때문에 열류에 확실히 좋은 복도 완화를 버림).
TOL = float(os.environ.get("TOL", 0.1))
G = {"tr_off": np.round(np.arange(-0.4, 1.201, 0.1), 2), "hci": np.array([1.0, 1.25, 1.5, 1.7, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0]),
     "tr_shift": np.arange(-150, 1, 15.), "c": np.round(np.arange(0, 0.401, 0.04), 2), "ti_off": np.round(np.arange(-0.5, 0.501, 0.1), 2)}
START = dict(hci=1.7, tr_shift=-60.0, c=0.0, ti_off=0.0, to_off=0.0, tr_off=0.3)
SHIFT0 = {"607": -90.0, "606": -75.0, "501": -45.0}


def P(u, N, x):
    p = {**bf.base(u, N), **{k: x[k] for k in ("hci", "tr_shift", "ti_off", "to_off")}, "tr_off": x.get("tr_off", 0.0)}
    if x["c"]: p["tro_damp"] = x["c"]
    return p


def ev(a):
    u, N, x = a; wi = bf.NS.index(N); p = P(u, N, x)
    l0 = float(td.S0[(td.S0.unit == u) & (td.S0.train_days == N) & (td.S0.case == "tr_shift")].lam.iloc[0])
    res = minimize_scalar(lambda l: fc.task((u, p, float(l)))[0][wi], bounds=(l0 * .5, l0 * 1.7), method="bounded", options=dict(xatol=1e-4))
    q, T, U = tc.sim_tsi(u, p, float(res.x), wi); qm, m = ep.data(u)[2], ep.data(u)[5]; Tm = ep.tsi(u); day = np.arange(len(q)) / 1440
    tr = ep.data(u)[3][wi]; ok = m & (day >= 180 / 1440); rq, rt = q - qm, T - Tm
    ms = lambda r, w: float(np.mean(r[ok & w] ** 2))
    return dict(unit=u, N=N, **x, lam=float(res.x), U=U, J=ms(rq, tr) + W ** 2 * max(0.0, ms(rt, tr) ** .5 - TOL) ** 2,
                q_train=ms(rq, tr) ** .5, q_after=ms(rq, day >= N) ** .5, tsi_train=ms(rt, tr) ** .5, tsi_after=ms(rt, day >= N) ** .5,
                tsi_bias_after=float(np.mean(rt[ok & (day >= N)])), q_d24_27=ms(rq, (day >= 3) & (day < 7)) ** .5, q_d28=ms(rq, day >= 7) ** .5)


if __name__ == "__main__":
    fc.prep(); E, FIN = [], []
    with Pool(4) as pool:
        for N in bf.NS:
            for u in ep.UNITS:
                x = {**START, "tr_shift": SHIFT0[u]}; best = pool.map(ev, [(u, N, x)])[0]; E.append({**best, "step": "start"})
                for it in range(5):
                    changed = False
                    for k, g in G.items():
                        R = pool.map(ev, [(u, N, {**x, k: float(v)}) for v in g]); E += [{**r, "step": f"pass{it}_{k}"} for r in R]
                        b = min(R, key=lambda r: r["J"])
                        if b["J"] < best["J"] - 1e-9 and b[k] != x[k]: x[k] = float(b[k]); best = b; changed = True
                        print(u, N, it, k, "->", x[k], f"J {best['J']:.3f} q {best['q_train']:.3f}/{best['q_after']:.3f} Tsi {best['tsi_train']:.3f}/{best['tsi_after']:.3f} U {best['U']:.3f}", flush=True)
                        pd.DataFrame(E).to_csv(OUT / "joint_fit_evals.csv", index=False)
                    if not changed: break
                FIN.append({**best, "edge": ",".join(k for k, g in G.items() if x[k] in (g.min(), g.max()) and k != "c")})
                pd.DataFrame(FIN).to_csv(OUT / "joint_fit.csv", index=False)
    pd.set_option("display.width", 250); print(pd.DataFrame(FIN).round(3).to_string(index=False))
