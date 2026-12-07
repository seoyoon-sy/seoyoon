"""시험: 실내 대류계수를 시계열로. hci(t) = 실측 q/(Ti-Tsi) 의 이동 중앙값 - 모델 복사계수 평균, 0.2~10 으로 자름.
q 를 써서 만든 값이므로 '순환'의 위험이 있어, 이동 창을 길게(60/180/360분) 바꿔 가며 RMSE 와 기간별 U 퍼짐을 본다.
비교 기준: 상수 hci 1.7 (기본).  실행: python src/try_hci_series.py   결과: results/hci_series/"""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
import calibrate_full as cf
from calibrate_cap import layers, parabola

OUT = Path(__file__).resolve().parents[1] / "results/hci_series"; OUT.mkdir(parents=True, exist_ok=True)
LAMS = np.round(np.arange(0.05, 0.1201, 0.0025), 4)
WINDOWS = [0, 60, 180, 360]          # 0 = 상수 1.7
WINS = [5, 7]


def hci_series(d, win):
    if win == 0:
        return np.full(len(d), 1.7)
    dT = (d.Ti - d.Tsi).values
    r = pd.Series(np.where(np.abs(dT) > 0.5, d.q.values / np.where(dT == 0, np.nan, dT), np.nan))
    h = r.rolling(win, center=True, min_periods=win // 4).median().interpolate(limit_direction="both").values
    return np.clip(h - 4.8, 0.2, 10.0)


def task(args):
    unit, win, lam = args
    d, mask = cf.data(unit); Ti = pd.Series(d.Ti.values).rolling(30, center=True, min_periods=1).mean().values
    To = pd.Series(d.To.values).rolling(30, center=True, min_periods=1).mean().values
    hc = hci_series(d, win); L = layers(1.0, lam); z = np.zeros(len(Ti))
    b = w.simulate(L, Ti, To, hci=hc); hi, ho = b["hi_tot"].mean(), b["ho_tot"].mean()
    tau, V = w.modes(L, hi, ho); hrb = b["hri"].mean() / 0.9
    M = [w.simulate(L, z, z, hci=hc, rad="linear", hrb=hrb, T_init=V[:, j])["q_in"] for j in (0, 1)]
    return unit, win, lam, b["q_in"], np.array(M), w.u_value(L, hi, ho), hc.mean()


if __name__ == "__main__":
    units = ["606", "607", "501"]
    with Pool(4) as p:
        R = p.map(task, [(u, win, l) for u in units for win in WINDOWS for l in LAMS])
    rows, wins = [], []
    for u in units:
        d, mask = cf.data(u); qm = d.q.values; n = len(qm)
        for win in WINDOWS:
            rs = [r for r in R if r[0] == u and r[1] == win]
            fits = []
            for _, _, lam, q0, M, U, hcm in rs:
                a = np.linalg.lstsq(M.T[mask], (qm - q0)[mask], rcond=None)[0]; fits.append((q0 + M.T @ a, U))
            rm = np.array([np.sqrt(np.mean((q - qm)[mask] ** 2)) for q, _ in fits]); lam, rr, e = parabola(LAMS, rm)
            k = int(np.argmin(rm)); q = fits[k][0]
            rh = pd.Series(np.where(mask, q - qm, np.nan)).rolling(60, center=True, min_periods=30).mean()
            Us = np.array([U for _, U in fits]); Ufull = np.interp(lam, LAMS, Us)
            sp = {}
            for D in WINS:
                Uw = []
                for s in range(0, n - D * 1440 + 1, 1440):
                    sl = slice(s, s + D * 1440); m = mask[sl]
                    if m.mean() < 0.5: continue
                    lw, _, _ = parabola(LAMS, np.array([((f[0] - qm)[sl][m] ** 2).sum() for f in fits]))
                    Uw.append(np.interp(lw, LAMS, Us)); wins.append(dict(unit=u, win=win, days=D, start=d.index[s], U=Uw[-1]))
                sp[D] = 100 * (max(Uw) - min(Uw)) / np.mean(Uw)
            rows.append(dict(unit=u, hci_window=win, hci_mean=rs[0][6], lam=lam, lam_edge=e, U=Ufull, rmse=rr, rmse_1h=np.nanstd(rh),
                             range5=sp[5], range7=sp[7]))
            np.save(OUT / f"q_{u}_{win}.npy", q.astype(np.float32))
    S = pd.DataFrame(rows); S.to_csv(OUT / "summary.csv", index=False); pd.DataFrame(wins).to_csv(OUT / "windows.csv", index=False)
    print(S.round(3).to_string(index=False))
