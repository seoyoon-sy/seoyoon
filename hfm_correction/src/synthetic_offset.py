"""정답을 아는 가짜 자료로 오프셋과 U 를 되찾을 수 있는지 시험 (501호 실측 Ti, To 사용).
정답: λ = 0.093, 실내 온도 오프셋 δ = +0.5 K, 초기 모드는 실측 맞춤값. 이 모델의 q 에 오차를 더해 가짜 실측을 만든다.
  A: 백색 잡음 0.18 W/m2 (실측 q 의 분 단위 잡음 크기)
  B: 백색 잡음 0.39 W/m2 (실측 맞춤 RMSE 와 같은 크기)
  C: 실측 맞춤의 실제 잔차 (모양이 있는 오차, RMSE 0.39)
각 경우 δ 를 −2 ~ +2 K 로 고정해 가며 λ, 초기 모드를 다시 맞춘 RMSE 프로파일과 U 를 구한다.
실행: python src/synthetic_offset.py   결과: results/offset_profile/synthetic_*"""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.optimize import lsq_linear
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
from calibrate_cap import data, parabola

OUT = Path(__file__).resolve().parents[1] / "results/offset_profile"
LAMS = np.linspace(0.04, 0.16, 37)
DELTAS = np.round(np.arange(-2.0, 2.01, 0.1), 2)
LAM_TRUE, D_TRUE = 0.093, 0.5
d, MASK = data("501"); Ti, To, QM = d.Ti.values, d.To.values, d.q.values; n = len(QM)


def resp(lam):
    L = w.with_lambda(w.WALL_309, lam); z = np.zeros(n)
    b = w.simulate(L, Ti, To); q0 = b["q_in"]
    phd = w.simulate(L, Ti + 1.0, To)["q_in"] - q0
    hi, ho = b["hi_tot"].mean(), b["ho_tot"].mean(); tau, V = w.modes(L, hi, ho); hrb = b["hri"].mean() / 0.9
    ph = [w.simulate(L, z, z, rad="linear", hrb=hrb, T_init=V[:, j])["q_in"] for j in (0, 1)]
    return q0, phd, ph, w.u_value(L, hi, ho)


def profile(R, y_obs):
    rows = []
    for dl in DELTAS:
        rm = []
        for q0, phd, ph, U in R:
            A = np.column_stack([p[MASK] for p in ph]); y = (y_obs - q0 - dl * phd)[MASK]; s = lsq_linear(A, y)
            rm.append(np.sqrt(np.mean((A @ s.x - y) ** 2)))
        lam, r, _ = parabola(LAMS, np.array(rm))
        rows.append(dict(delta=dl, lam=lam, rmse=r, U=np.interp(lam, LAMS, [x[3] for x in R])))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    with Pool(4) as p:
        R = p.map(resp, LAMS)
    # 정답 모델 (λ 0.093 근처 격자를 선형 보간하지 않고 직접 계산)
    q0, phd, ph, U_true = resp(LAM_TRUE)
    A = np.column_stack([p[MASK] for p in ph]); a = lsq_linear(A, (QM - q0 - D_TRUE * phd)[MASK]).x
    q_true = q0 + D_TRUE * phd + a[0] * ph[0] + a[1] * ph[1]
    # 실제 잔차: 실측을 δ = 0 모델로 맞춘 나머지
    i0 = int(np.argmin(np.abs(LAMS - LAM_TRUE))); q00, _, ph0, _ = R[i0]
    A0 = np.column_stack([p[MASK] for p in ph0]); a0 = lsq_linear(A0, (QM - q00)[MASK]).x
    real_res = QM - (q00 + a0[0] * ph0[0] + a0[1] * ph0[1])
    rng = np.random.default_rng(0)
    cases = {"A_white_0.18": rng.normal(0, 0.18, n), "B_white_0.39": rng.normal(0, 0.39, n), "C_real_residual": real_res}
    out = []
    for name, e in cases.items():
        P = profile(R, q_true + e); P.insert(0, "case", name); out.append(P)
        b = P.loc[P.rmse.idxmin()]
        print(f"{name}: 찾은 δ {b.delta:+.1f} (정답 +0.5), U {b.U:.3f} (정답 {U_true:.3f}), RMSE {b.rmse:.4f}; "
              f"δ ±1 K 떨어지면 RMSE +{100*(P.set_index('delta').rmse.loc[[-0.5, 1.5]].mean()/b.rmse-1):.1f} %")
    P = pd.concat(out); P.to_csv(OUT / "synthetic_profile.csv", index=False)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for name, g in P.groupby("case"):
        axs[0].plot(g.delta, g.rmse / g.rmse.min(), label=name); axs[1].plot(g.delta, g.U, label=name)
    for ax in axs: ax.axvline(D_TRUE, color="k", ls=":", lw=1); ax.grid(alpha=.3); ax.set_xlabel("fixed offset δ, K")
    axs[1].axhline(U_true, color="k", ls=":", lw=1)
    axs[0].set_ylabel("RMSE / minimum RMSE"); axs[1].set_ylabel("U at best λ, W/(m²K)"); axs[0].legend(frameon=False)
    fig.suptitle(f"Synthetic test (501 Ti/To): truth δ = +{D_TRUE} K, U = {U_true:.3f}  (dotted = truth)")
    fig.tight_layout(); fig.savefig(OUT / "fig_synthetic_offset.png", dpi=150)
