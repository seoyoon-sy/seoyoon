"""교수님 목록대로의 미지수: U(λ 로 조절) + 실내외 온도 오프셋(±0.3 K) + 실내·실외 대류계수. 열용량은 설계값 그대로.
1단계 (전체 기간 한 번): 대류계수 격자(HCI x HCO) x λ 격자 전수 탐색, 오프셋과 초기 모드 2개는 범위 제한 선형 최소제곱.
2단계 (하루 간격 5일·7일 창): 1단계 값(대류계수, 오프셋, 초기 모드)을 고정하고 λ 만 맞춤 -> 창 U (그 대류계수로 계산한 공기 대 공기 U).
비교 조합: none(기본 대류계수, 오프셋 없음) / offset / h / h+offset.
실행: python src/calibrate_hconv.py [세대 ...]    결과: results/hconv/"""
import sys, itertools
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
import calibrate_full as cf
from calibrate_cap import layers, parabola

OUT = Path(__file__).resolve().parents[1] / "results/hconv"; OUT.mkdir(parents=True, exist_ok=True)
LAMS = np.round(np.arange(0.05, 0.1201, 0.0025), 4)
HCI = [0.5, 1.0, 1.7, 2.5, 3.5, 5.0]
HCO = [2.0, 4.2, 8.0, 15.0]
WINS = [5, 7]
VARIANTS = {"none": (False, []), "offset": (False, ["Ti", "To"]), "h": (True, []), "h+offset": (True, ["Ti", "To"])}


def task(args):
    """(세대, hci, hco): λ 격자마다 [q0, 실내 공기 +1K, 실외 공기 +1K, 0, 0, 모드1, 모드2] (calibrate_full 과 같은 열 순서)."""
    unit, hci, hco = args
    d, _ = cf.data(unit); Ti, To = d.Ti.values, d.To.values; n = len(Ti); z = np.zeros(n)
    A = np.zeros((len(LAMS), 7, n), np.float32); H = np.zeros((len(LAMS), 2))
    for k, lam in enumerate(LAMS):
        L = layers(1.0, lam)
        b = w.simulate(L, Ti, To, hci=hci, hco=hco); q0 = b["q_in"]
        A[k, 0] = q0
        A[k, 1] = w.simulate(L, Ti + 1, To, Tri=Ti, hci=hci, hco=hco)["q_in"] - q0
        A[k, 2] = w.simulate(L, Ti, To + 1, Tro=To, hci=hci, hco=hco)["q_in"] - q0
        hi, ho = b["hi_tot"].mean(), b["ho_tot"].mean(); H[k] = hi, ho
        tau, V = w.modes(L, hi, ho); hrb = b["hri"].mean() / 0.9
        for j in (0, 1):
            A[k, 5 + j] = w.simulate(L, z, z, hci=hci, hco=hco, rad="linear", hrb=hrb, T_init=V[:, j])["q_in"]
    return A, H


def run(unit, pool):
    d, mask = cf.data(unit); qm = d.q.values; n = len(qm)
    combos = list(itertools.product(HCI, HCO))
    print(f"[{unit}] 대류계수 조합 {len(combos)} x λ {len(LAMS)}", flush=True)
    res = dict(zip(combos, pool.map(task, [(unit, a, b) for a, b in combos])))
    grid, s1, wins = [], [], []
    for (hci, hco), (A, H) in res.items():
        for vname, (_, offs) in VARIANTS.items():
            rm = [cf.fit(A[k], qm, mask, offs)[1] for k in range(len(LAMS))]
            lam, r, edge = parabola(LAMS, np.array(rm))
            grid.append(dict(unit=unit, hci=hci, hco=hco, variant=vname, lam=lam, lam_edge=edge, rmse=r))
    G = pd.DataFrame(grid); G.to_csv(OUT / f"{unit}_grid.csv", index=False)
    for vname, (fit_h, offs) in VARIANTS.items():
        g = G[G.variant == vname]
        if not fit_h:
            g = g[(g.hci == 1.7) & (g.hco == 4.2)]
        b = g.loc[g.rmse.idxmin()]; hci, hco = float(b.hci), float(b.hco)
        A, H = res[(hci, hco)]
        k = int(np.argmin(np.abs(LAMS - b.lam))); x, _ = cf.fit(A[k], qm, mask, offs); hi, ho = H[k]
        U_full = w.u_value(layers(1.0, b.lam), hi, ho)
        s1.append(dict(unit=unit, variant=vname, hci=hci, hco=hco, hci_edge=hci in (HCI[0], HCI[-1]) and fit_h,
                       hco_edge=hco in (HCO[0], HCO[-1]) and fit_h, lam=b.lam, lam_edge=b.lam_edge, U_full=U_full, rmse=b.rmse,
                       dTi=x.get("Ti", 0.0), dTo=x.get("To", 0.0)))
        R = np.array([cf.model(A[j], x) - qm for j in range(len(LAMS))])
        for D in WINS:
            for s in range(0, n - D * 1440 + 1, 1440):
                sl = slice(s, s + D * 1440); m = mask[sl]
                if m.mean() < 0.5: continue
                lw, _, e = parabola(LAMS, (R[:, sl][:, m] ** 2).sum(1))
                wins.append(dict(unit=unit, variant=vname, days=D, start=d.index[s], lam=lw, edge=e, U=w.u_value(layers(1.0, lw), hi, ho)))
        print(f"  {vname:<9s} hci {hci:.1f} hco {hco:.1f} λ {b.lam:.4f} U {U_full:.3f} RMSE {b.rmse:.3f} dTi {x.get('Ti', 0):+.2f} dTo {x.get('To', 0):+.2f}", flush=True)
    pd.DataFrame(s1).to_csv(OUT / f"{unit}_stage1.csv", index=False); pd.DataFrame(wins).to_csv(OUT / f"{unit}_windows.csv", index=False)


def summarize(units):
    rows = []
    for u in units:
        W = pd.read_csv(OUT / f"{u}_windows.csv", parse_dates=["start"]); S1 = pd.read_csv(OUT / f"{u}_stage1.csv").set_index("variant")
        for D in WINS:
            iso = pd.read_csv(OUT.parent / f"iso_windows/{u}_{D}d.csv")
            rows.append(dict(unit=u, days=D, method="ISO", n=len(iso), U_mean=iso.U.mean(), U_min=iso.U.min(), U_max=iso.U.max(),
                             range_pct=100 * (iso.U.max() - iso.U.min()) / iso.U.mean()))
            for v, g in W[W.days == D].groupby("variant", sort=False):
                rows.append(dict(unit=u, days=D, method=v, n=len(g), U_mean=g.U.mean(), U_min=g.U.min(), U_max=g.U.max(),
                                 range_pct=100 * (g.U.max() - g.U.min()) / g.U.mean(), hci=S1.loc[v, "hci"], hco=S1.loc[v, "hco"],
                                 dTi=S1.loc[v, "dTi"], dTo=S1.loc[v, "dTo"], rmse=S1.loc[v, "rmse"]))
    S = pd.DataFrame(rows); S.to_csv(OUT / "summary.csv", index=False); return S


def plot(units):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.dates as mdates
    cols = {"ISO": "#888888", "none": "#1f77b4", "offset": "#9467bd", "h": "#d62728", "h+offset": "#2ca02c"}
    fig, axs = plt.subplots(len(units), len(WINS), figsize=(12, 3.3 * len(units)), squeeze=False)
    for i, u in enumerate(units):
        W = pd.read_csv(OUT / f"{u}_windows.csv", parse_dates=["start"])
        for j, D in enumerate(WINS):
            ax = axs[i, j]; iso = pd.read_csv(OUT.parent / f"iso_windows/{u}_{D}d.csv", parse_dates=["start"])
            ax.plot(iso.start, iso.U, "o-", color=cols["ISO"], ms=4, label="ISO average")
            for v, g in W[W.days == D].groupby("variant", sort=False):
                ax.plot(g.start, g.U, "o-", color=cols[v], ms=3, lw=1.2, label=f"dynamic: {v}")
            ax.set_title(f"{u}, {D}-day windows", fontsize=10); ax.grid(alpha=.3); ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
            if j == 0: ax.set_ylabel("U, W/(m²K)")
    axs[0, 0].legend(frameon=False, fontsize=7, ncol=2)
    fig.suptitle("Unknowns: U + temperature offsets (±0.3 K) + convective coefficients, fixed from one full-period fit")
    fig.tight_layout(); fig.savefig(OUT / "fig_hconv_windows.png", dpi=150)


if __name__ == "__main__":
    units = [a for a in sys.argv[1:] if not a.startswith("-")] or ["606", "607", "501"]
    if "--plot" not in sys.argv:
        with Pool(4) as pool:
            for u in units: run(u, pool)
    S = summarize(units); pd.set_option("display.width", 220); print(S.round(3).to_string(index=False)); plot(units)
