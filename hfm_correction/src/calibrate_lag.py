"""경계조건 시간지연: 벽이 실제로 느끼는 실내·실외 온도가 센서 공기온도보다 늦게 따라간다고 보고(1차 지연, 시정수 τi, τo),
U(λ) + 지연 + 실내외 온도 오프셋(±0.3 K) 을 맞춘다. 열용량·대류계수는 설계값 그대로.
열용량을 줄이면 벽 응답이 빨라지는데, 같은 효과를 경계조건 쪽(온도가 벽에 전달되는 시간)으로 낼 수 있는지 보는 것.
1단계 (전체 기간 한 번): τi x τo x λ 격자 전수 탐색, 오프셋과 초기 모드는 범위 제한 선형 최소제곱.
2단계 (하루 간격 5일·7일 창): 1단계 값 고정, λ 만 맞춤 -> 창 U.
실행: python src/calibrate_lag.py [세대 ...]    결과: results/lag/"""
import sys, itertools
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
import calibrate_full as cf
from calibrate_cap import layers, parabola

OUT = Path(__file__).resolve().parents[1] / "results/lag"; OUT.mkdir(parents=True, exist_ok=True)
LAMS = np.round(np.arange(0.05, 0.1201, 0.0025), 4)
TAUS = [0, 15, 30, 60, 120, 240]          # 분
WINS = [5, 7]
VARIANTS = {"none": (False, []), "offset": (False, ["Ti", "To"]), "lag": (True, []), "lag+offset": (True, ["Ti", "To"])}


def lag(x, tau):
    if tau == 0:
        return x.copy()
    a = 1 - np.exp(-1.0 / tau); y = np.empty_like(x); y[0] = x[0]
    for k in range(1, len(x)):
        y[k] = y[k - 1] + a * (x[k] - y[k - 1])
    return y


def task(args):
    unit, ti, to = args
    d, _ = cf.data(unit); Ti, To = lag(d.Ti.values, ti), lag(d.To.values, to); n = len(Ti); z = np.zeros(n)
    A = np.zeros((len(LAMS), 7, n), np.float32); H = np.zeros((len(LAMS), 2))
    for k, lam in enumerate(LAMS):
        L = layers(1.0, lam)
        b = w.simulate(L, Ti, To); q0 = b["q_in"]
        A[k, 0] = q0
        A[k, 1] = w.simulate(L, Ti + 1, To, Tri=Ti)["q_in"] - q0
        A[k, 2] = w.simulate(L, Ti, To + 1, Tro=To)["q_in"] - q0
        hi, ho = b["hi_tot"].mean(), b["ho_tot"].mean(); H[k] = hi, ho
        tau, V = w.modes(L, hi, ho); hrb = b["hri"].mean() / 0.9
        for j in (0, 1):
            A[k, 5 + j] = w.simulate(L, z, z, rad="linear", hrb=hrb, T_init=V[:, j])["q_in"]
    return A, H


def run(unit, pool):
    d, mask = cf.data(unit); qm = d.q.values; n = len(qm)
    combos = list(itertools.product(TAUS, TAUS))
    print(f"[{unit}] 지연 조합 {len(combos)} x λ {len(LAMS)}", flush=True)
    res = dict(zip(combos, pool.map(task, [(unit, a, b) for a, b in combos])))
    grid, s1, wins = [], [], []
    for key, (A, H) in res.items():
        for vname, (_, offs) in VARIANTS.items():
            rm = [cf.fit(A[k], qm, mask, offs)[1] for k in range(len(LAMS))]
            lam, r, edge = parabola(LAMS, np.array(rm))
            grid.append(dict(unit=unit, tau_i=key[0], tau_o=key[1], variant=vname, lam=lam, lam_edge=edge, rmse=r))
    G = pd.DataFrame(grid); G.to_csv(OUT / f"{unit}_grid.csv", index=False)
    for vname, (fit_lag, offs) in VARIANTS.items():
        g = G[G.variant == vname]
        if not fit_lag:
            g = g[(g.tau_i == 0) & (g.tau_o == 0)]
        b = g.loc[g.rmse.idxmin()]; key = (int(b.tau_i), int(b.tau_o)); A, H = res[key]
        k = int(np.argmin(np.abs(LAMS - b.lam))); x, _ = cf.fit(A[k], qm, mask, offs); hi, ho = H[k]
        U_full = w.u_value(layers(1.0, b.lam), hi, ho)
        s1.append(dict(unit=unit, variant=vname, tau_i=key[0], tau_o=key[1], lam=b.lam, lam_edge=b.lam_edge, U_full=U_full,
                       rmse=b.rmse, dTi=x.get("Ti", 0.0), dTo=x.get("To", 0.0)))
        R = np.array([cf.model(A[j], x) - qm for j in range(len(LAMS))])
        for D in WINS:
            for s in range(0, n - D * 1440 + 1, 1440):
                sl = slice(s, s + D * 1440); m = mask[sl]
                if m.mean() < 0.5: continue
                lw, _, e = parabola(LAMS, (R[:, sl][:, m] ** 2).sum(1))
                wins.append(dict(unit=unit, variant=vname, days=D, start=d.index[s], lam=lw, edge=e, U=w.u_value(layers(1.0, lw), hi, ho)))
        print(f"  {vname:<10s} τi {key[0]:3d} τo {key[1]:3d} λ {b.lam:.4f} U {U_full:.3f} RMSE {b.rmse:.3f} "
              f"dTi {x.get('Ti', 0):+.2f} dTo {x.get('To', 0):+.2f}", flush=True)
    pd.DataFrame(s1).to_csv(OUT / f"{unit}_stage1.csv", index=False); pd.DataFrame(wins).to_csv(OUT / f"{unit}_windows.csv", index=False)


def summarize(units):
    rows = []
    for u in units:
        W = pd.read_csv(OUT / f"{u}_windows.csv"); S1 = pd.read_csv(OUT / f"{u}_stage1.csv").set_index("variant")
        for D in WINS:
            for v, g in W[W.days == D].groupby("variant", sort=False):
                rows.append(dict(unit=u, days=D, method=v, n=len(g), U_mean=g.U.mean(), range_pct=100 * (g.U.max() - g.U.min()) / g.U.mean(),
                                 tau_i=S1.loc[v, "tau_i"], tau_o=S1.loc[v, "tau_o"], rmse=S1.loc[v, "rmse"]))
    S = pd.DataFrame(rows); S.to_csv(OUT / "summary.csv", index=False); return S


if __name__ == "__main__":
    units = [a for a in sys.argv[1:] if not a.startswith("-")] or ["606", "607", "501"]
    if "--summary" not in sys.argv:
        with Pool(4) as pool:
            for u in units: run(u, pool)
    pd.set_option("display.width", 220); print(summarize(units).round(3).to_string(index=False))
