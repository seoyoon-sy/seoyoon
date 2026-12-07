"""실내외 공기온도의 0.1 K 깜빡임(양자화)을 이동평균으로 평탄하게 한 뒤 다시 맞춘다.
대류계수는 results/hconv 1단계에서 고른 값을 고정하고, λ 격자 + 오프셋 + 초기 모드 2개를 맞춘다.
비교: 평탄화 창 0(원본) / 15 / 30 / 60 분 x (조정 안 함, 대류계수+오프셋).
실행: python src/calibrate_smooth.py    결과: results/smooth/"""
import sys, itertools
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
import calibrate_full as cf
from calibrate_cap import layers, parabola
from calibrate_hconv import LAMS, WINS

OUT = Path(__file__).resolve().parents[1] / "results/smooth"; OUT.mkdir(parents=True, exist_ok=True)
HC = Path(__file__).resolve().parents[1] / "results/hconv"
SMOOTH = [0, 15, 30, 60]
VARIANTS = {"none": [], "h+offset": ["Ti", "To"]}


def flat(x, m):
    """중심 이동평균 m 분 (양 끝은 있는 만큼만)."""
    return x.copy() if m == 0 else pd.Series(x).rolling(m, center=True, min_periods=1).mean().values


def task(args):
    unit, m, hci, hco = args
    d, _ = cf.data(unit); Ti, To = flat(d.Ti.values, m), flat(d.To.values, m); n = len(Ti); z = np.zeros(n)
    A = np.zeros((len(LAMS), 7, n), np.float32); H = np.zeros((len(LAMS), 2))
    for k, lam in enumerate(LAMS):
        L = layers(1.0, lam); b = w.simulate(L, Ti, To, hci=hci, hco=hco); A[k, 0] = b["q_in"]
        A[k, 1] = w.simulate(L, Ti + 1, To, Tri=Ti, hci=hci, hco=hco)["q_in"] - A[k, 0]
        A[k, 2] = w.simulate(L, Ti, To + 1, Tro=To, hci=hci, hco=hco)["q_in"] - A[k, 0]
        hi, ho = b["hi_tot"].mean(), b["ho_tot"].mean(); H[k] = hi, ho
        tau, V = w.modes(L, hi, ho); hrb = b["hri"].mean() / 0.9
        for j in (0, 1):
            A[k, 5 + j] = w.simulate(L, z, z, hci=hci, hco=hco, rad="linear", hrb=hrb, T_init=V[:, j])["q_in"]
    return A, H


def main(units):
    S1 = {u: pd.read_csv(HC / f"{u}_stage1.csv").set_index("variant") for u in units}
    jobs = [(u, m, v, float(S1[u].loc[v, "hci"]), float(S1[u].loc[v, "hco"])) for u in units for m in SMOOTH for v in VARIANTS]
    with Pool() as p:
        res = p.map(task, [(u, m, a, b) for u, m, v, a, b in jobs])
    rows, wins, models = [], [], {}
    for (u, m, v, hci, hco), (A, H) in zip(jobs, res):
        d, mask = cf.data(u); qm = d.q.values; n = len(qm); offs = VARIANTS[v]
        rm = [cf.fit(A[k], qm, mask, offs)[1] for k in range(len(LAMS))]
        lam, _, _ = parabola(LAMS, np.array(rm)); k = int(np.argmin(np.abs(LAMS - lam)))
        x, rmse = cf.fit(A[k], qm, mask, offs); q = cf.model(A[k], x); hi, ho = H[k]
        r = np.where(mask, q - qm, np.nan); rh = pd.Series(r).rolling(60, center=True, min_periods=30).mean()
        fast = np.nanstd(np.diff(np.where(mask, q, np.nan)))  # 모델 1분 변화량의 표준편차 (톱니 크기)
        rows.append(dict(unit=u, smooth=m, variant=v, hci=hci, hco=hco, lam=lam, U=w.u_value(layers(1.0, lam), hi, ho),
                         rmse=rmse, rmse_1h=np.nanstd(rh), model_step_std=fast, dTi=x.get("Ti", 0.0), dTo=x.get("To", 0.0)))
        models[(u, m, v)] = q
        R = np.array([cf.model(A[j], x) - qm for j in range(len(LAMS))])
        for D in WINS:
            for s in range(0, n - D * 1440 + 1, 1440):
                sl = slice(s, s + D * 1440); mm = mask[sl]
                if mm.mean() < 0.5: continue
                lw, _, _ = parabola(LAMS, (R[:, sl][:, mm] ** 2).sum(1))
                wins.append(dict(unit=u, smooth=m, variant=v, days=D, start=d.index[s], U=w.u_value(layers(1.0, lw), hi, ho)))
        print(f"[{u}] 평탄화 {m:2d}분 {v:<9s} λ {lam:.4f} RMSE {rmse:.3f} 1시간 {np.nanstd(rh):.3f} 톱니 {fast:.3f}", flush=True)
    R = pd.DataFrame(rows); W = pd.DataFrame(wins)
    g = W.groupby(["unit", "smooth", "variant", "days"]).U
    sp = (100 * (g.max() - g.min()) / g.mean()).rename("range_pct").reset_index()
    R.to_csv(OUT / "summary.csv", index=False); W.to_csv(OUT / "windows.csv", index=False); sp.to_csv(OUT / "window_range.csv", index=False)
    np.savez_compressed(OUT / "models.npz", **{f"{u}_{m}_{v}": q for (u, m, v), q in models.items()})
    print(R.round(3).to_string(index=False)); print(sp.round(2).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:] or ["606", "607", "501"])
