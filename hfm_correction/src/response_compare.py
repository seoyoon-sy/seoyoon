"""응답 속도 보정 변수 비교: 열용량 배율 대신 경계조건으로 응답을 조절하면 어떤가.
변수 하나씩(나머지는 기본값), 값마다 λ 격자 + 초기 모드 2개를 다시 맞춰 7일 q RMSE 를 구하고,
가장 좋은 값에서 롤링 U (1일, 3일) 의 CV 와 기울기를 계산한다.
  shift : 실내외 온도를 s 분 늦춰서 넣음 (+ 는 벽이 더 늦게 반응, - 는 더 빨리)
  tifilt: 실내 온도에 1차 지연 필터 (시간상수 분). 벽이 보는 실내 온도를 완만하게
  hci   : 실내 대류계수
  cap   : 조적층 열용량 배율 (calibrate_cap.py 와 같은 계산, 비교용)
실행: python src/response_compare.py [세대 ...]   결과: results/response/"""
import sys
from pathlib import Path
from dataclasses import replace
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.optimize import lsq_linear
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
from calibrate_cap import data, parabola, LAMS, SKIP

OUT = Path(__file__).resolve().parents[1] / "results/response"; OUT.mkdir(parents=True, exist_ok=True)
VARS = {
    "shift": [-180, -120, -60, -30, 0, 30, 60, 120, 180],
    "tifilt": [0, 15, 30, 60, 120, 240, 480],
    "hci": [0.5, 1.0, 1.7, 3.0, 5.0],
    "cap": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2],
}
DEFAULT = dict(shift=0, tifilt=0, hci=1.7, cap=1.0)


def lag(x, s):
    if s == 0: return x
    return np.r_[np.full(s, x[0]), x[:-s]] if s > 0 else np.r_[x[-s:], np.full(-s, x[-1])]


def lowpass(x, tau_min):
    if tau_min == 0: return x
    a = 1 - np.exp(-1.0 / tau_min); y = np.empty_like(x); y[0] = x[0]
    for k in range(1, len(x)): y[k] = y[k - 1] + a * (x[k] - y[k - 1])
    return y


def setup(unit, var, val):
    d, mask = data(unit); Ti, To = d.Ti.values.copy(), d.To.values.copy()
    hci, cap = 1.7, 1.0
    if var == "shift": Ti, To = lag(Ti, int(val)), lag(To, int(val))
    elif var == "tifilt": Ti = lowpass(Ti, val)
    elif var == "hci": hci = val
    elif var == "cap": cap = val
    return d, mask, Ti, To, hci, cap


def layers(cap, lam):
    return w.with_lambda([L if L.name == w.INSULATION else replace(L, rho=L.rho * cap) for L in w.WALL_309], lam)


def task(args):
    unit, var, val = args
    d, mask, Ti, To, hci, cap = setup(unit, var, val); qm = d.q.values; n = len(qm); z = np.zeros(n)
    res, rms, hh = [], [], []
    for lam in LAMS:
        L = layers(cap, lam); b = w.simulate(L, Ti, To, hci=hci)
        hi, ho = b["hi_tot"].mean(), b["ho_tot"].mean(); tau, V = w.modes(L, hi, ho); hrb = b["hri"].mean() / 0.9
        ph = [w.simulate(L, z, z, hci=hci, rad="linear", hrb=hrb, T_init=V[:, j])["q_in"] for j in (0, 1)]
        A = np.column_stack([p[mask] for p in ph]); y = (qm - b["q_in"])[mask]; s = lsq_linear(A, y)
        rms.append(np.sqrt(np.mean((A @ s.x - y) ** 2))); res.append((b["q_in"], ph, s.x)); hh.append((hi, ho))
    lam_s, r, edge = parabola(LAMS, np.array(rms)); i = int(np.argmin(rms))
    a = res[i][2]                                    # 2단계: 초기 모드는 λ 격자 최적값에서 고정
    R = np.array([q0 + a[0] * ph[0] + a[1] * ph[1] - qm for q0, ph, _ in res])
    hi, ho = hh[i]; U7 = w.u_value(layers(cap, lam_s), hi, ho)
    roll = {}
    for Ld in (1, 3):
        nw = Ld * 1440; U, t = [], []
        for s0 in range(0, n - nw + 1, 60):
            sl = slice(s0, s0 + nw); m = mask[sl]
            if m.mean() < 0.5: continue
            lw, _, _ = parabola(LAMS, (R[:, sl][:, m] ** 2).sum(1)); U.append(w.u_value(layers(cap, lw), hi, ho)); t.append(s0 / 1440)
        U = np.array(U); roll[Ld] = (100 * U.std() / U.mean(), np.polyfit(t, U, 1)[0])
    return dict(unit=unit, var=var, value=val, lam=lam_s, lam_edge=edge, U7=U7, rmse=r,
                cv1=roll[1][0], slope1=roll[1][1], cv3=roll[3][0], slope3=roll[3][1])


if __name__ == "__main__":
    units = sys.argv[1:] or ["501", "606", "607"]
    tasks = [(u, v, x) for u in units for v, xs in VARS.items() for x in xs]
    with Pool(4) as p:
        R = pd.DataFrame(p.map(task, tasks))
    R.to_csv(OUT / "grid.csv", index=False)
    best = R.loc[R.groupby(["unit", "var"]).rmse.idxmin()]
    base = R[(R["var"] == "cap") & (R.value == 1.0)].assign(var="none")
    S = pd.concat([base, best]).sort_values(["unit", "var"]); S.to_csv(OUT / "best.csv", index=False)
    pd.set_option("display.width", 200)
    print(S.round(4).to_string(index=False))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    labs = dict(shift="temperature time shift, min (+ = slower)", tifilt="indoor temp. low-pass τ, min",
                hci="indoor convective coeff.", cap="masonry heat-capacity scale")
    fig, axs = plt.subplots(3, 4, figsize=(15, 9))
    for j, v in enumerate(VARS):
        for u in units:
            g = R[(R.unit == u) & (R["var"] == v)].sort_values("value")
            axs[0, j].plot(g.value, g.rmse, "o-", ms=3, label=u)
            axs[1, j].plot(g.value, g.cv3, "o-", ms=3, label=u)
            axs[2, j].plot(g.value, g.U7, "o-", ms=3, label=u)
        for ax in axs[:, j]: ax.axvline(DEFAULT[v], color="#888888", ls="--", lw=1); ax.grid(alpha=.3)
        axs[2, j].set_xlabel(labs[v])
    axs[0, 0].set_ylabel("7-day q RMSE, W/m²"); axs[1, 0].set_ylabel("3-day rolling U CV, %"); axs[2, 0].set_ylabel("7-day U, W/(m²K)")
    axs[0, 0].legend(frameon=False)
    fig.suptitle("Ways to change the response speed: one variable at a time, λ and initial state refitted (dashed = default)")
    fig.tight_layout(); fig.savefig(OUT / "fig_response_compare.png", dpi=150)
