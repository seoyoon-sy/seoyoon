"""동적 U 의 시간 하락 경향 원인 확인.
가정을 하나씩 바꿔 1단계(7일 λ + 초기 모드 2개, 오프셋 없음)와 1일 롤링 λ 를 다시 계산하고,
  - 7일 q RMSE (모델이 실측을 얼마나 잘 따라가나)
  - 1일 구간 U 의 시간 기울기 (W/m2K per day) 와 CV
가 어떻게 바뀌는지 본다. 하락의 원인이라면 그 가정을 고칠 때 RMSE 와 기울기가 함께 줄어야 한다.
후보: (1) 실내 대류계수 hci, (2) 조적층 열용량, (3) 첫 48 h 구간 제외(초기 상태), (4) 시간에 따라 변하는 λ(함수율) 은 직접 시험 불가 -> 나머지로 설명되지 않는 부분.
실행: python src/drift_study.py   결과: results/drift/"""
import sys, itertools
from pathlib import Path
from dataclasses import replace
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.optimize import lsq_linear
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
from field_data import load

OUT = Path(__file__).resolve().parents[1] / "results/drift"; OUT.mkdir(parents=True, exist_ok=True)
UNITS = ["501", "606", "607", "1204"]
LAMS = np.linspace(0.035, 0.14, 29)
SKIP = 180
VARIANTS = {                     # 이름: (hci, 조적층 열용량 배율)
    "base": (1.7, 1.0),
    "hci_1.0": (1.0, 1.0), "hci_3.0": (3.0, 1.0), "hci_5.0": (5.0, 1.0),
    "cap_x0.6": (1.7, 0.6), "cap_x1.5": (1.7, 1.5), "cap_x2.0": (1.7, 2.0),
    "cap_x0.4": (1.7, 0.4), "cap_x0.5": (1.7, 0.5), "cap_x0.7": (1.7, 0.7), "cap_x0.8": (1.7, 0.8), "cap_x0.9": (1.7, 0.9),
}


def data(unit):
    d = load(f"{unit}호", "2022-12-21", 7)
    if unit == "501":
        d = d.copy(); d["ti_filled"] = d.ti_filled
    return d


def layers(cap):
    return [L if L.name == w.INSULATION else replace(L, rho=L.rho * cap) for L in w.WALL_309]


def resp(Ti, To, lam, hci, cap):
    L = w.with_lambda(layers(cap), lam)
    b = w.simulate(L, Ti, To, hci=hci)
    tau, V = w.modes(L, b["hi_tot"].mean(), b["ho_tot"].mean())
    z = np.zeros(len(Ti)); hrb = b["hri"].mean() / 0.9
    ph = [w.simulate(L, z, z, hci=hci, rad="linear", hrb=hrb, T_init=V[:, j])["q_in"] for j in (0, 1)]
    return b["q_in"], ph, b["hi_tot"].mean(), b["ho_tot"].mean()


def task(args):
    unit, vname = args
    hci, cap = VARIANTS[vname]
    d = data(unit); Ti, To, qm = d.Ti.values, d.To.values, d.q.values; n = len(Ti)
    mask = (np.arange(n) >= SKIP) & ~d.ti_filled.values
    R = [resp(Ti, To, l, hci, cap) for l in LAMS]
    rm, coef = [], []
    for q0, ph, _, _ in R:
        A = np.column_stack([p[mask] for p in ph]); s = lsq_linear(A, (qm - q0)[mask])
        rm.append(np.sqrt(np.mean((A @ s.x - (qm - q0)[mask]) ** 2))); coef.append(s.x)
    i = int(np.argmin(rm)); a = coef[i]
    hi, ho = R[i][2], R[i][3]
    U_of = lambda lam: w.u_value(w.with_lambda(layers(cap), lam), hi, ho)
    res = np.array([q0 + a[0] * ph[0] + a[1] * ph[1] - qm for q0, ph, _, _ in R])
    rows = []
    for s in range(0, n - 1440 + 1, 60):
        sl = slice(s, s + 1440); m = mask[sl]
        if m.mean() < 0.5:
            continue
        sse = (res[:, sl][:, m] ** 2).sum(1); j = int(np.argmin(sse))
        if 0 < j < len(LAMS) - 1:
            x0, x1, x2 = LAMS[j - 1:j + 2]; y0, y1, y2 = sse[j - 1:j + 2]
            den = (y0 - 2 * y1 + y2); lam_w = x1 + 0.5 * (x1 - x0) * (y0 - y2) / den if den > 0 else x1
        else:
            lam_w = LAMS[j]
        t_mid = (s + 720) / 1440
        dTi = (Ti[min(s + 1439, n - 1)] - Ti[s])          # 구간 동안 실내온도 변화
        rows.append(dict(unit=unit, variant=vname, t_mid_day=t_mid, U=U_of(lam_w), lam=lam_w, dTi=dTi,
                         Ti_mean=Ti[sl].mean(), edge=(j == 0 or j == len(LAMS) - 1)))
    roll = pd.DataFrame(rows)
    def slope(df):
        return np.polyfit(df.t_mid_day, df.U, 1)[0] if len(df) > 2 else np.nan
    late = roll[roll.t_mid_day >= 2.5]
    summ = dict(unit=unit, variant=vname, hci=hci, cap=cap, lam7=LAMS[i], U7=U_of(LAMS[i]), rmse=rm[i],
                lam7_at_edge=(i == 0 or i == len(LAMS) - 1),
                cv1d=100 * roll.U.std(ddof=0) / roll.U.mean(), slope_per_day=slope(roll),
                slope_after48h=slope(late), cv1d_after48h=100 * late.U.std(ddof=0) / late.U.mean(),
                corr_U_dTi=np.corrcoef(roll.U, roll.dTi)[0, 1], n_edge=int(roll.edge.sum()))
    return summ, roll


if __name__ == "__main__":
    only = sys.argv[1:]                       # 변형 이름을 주면 그것만 계산하고 기존 결과에 합침
    tasks = list(itertools.product(UNITS, only or VARIANTS))
    with Pool(4) as p:
        out = p.map(task, tasks)
    S = pd.DataFrame([o[0] for o in out]); Rr = pd.concat([o[1] for o in out])
    if only and (OUT / "summary.csv").exists():
        S0 = pd.read_csv(OUT / "summary.csv"); R0 = pd.read_csv(OUT / "rolling_1d.csv")
        S = pd.concat([S0[~S0.variant.isin(only)], S]); Rr = pd.concat([R0[~R0.variant.isin(only)], Rr])
    S.to_csv(OUT / "summary.csv", index=False); Rr.to_csv(OUT / "rolling_1d.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.float_format", lambda x: f"{x:.4g}")
    print(S.drop(columns=["hci", "cap"]).to_string(index=False))
