"""대류계수 격자를 넓고 촘촘하게 + 온도 오프셋 범위 ±0.3 K / ±1 K 비교.
calibrate_hconv 의 성긴 격자(6x4)에서 hci, hco, 오프셋이 모두 범위 끝에 붙었으므로, 끝에 막혀 잃는 몫을 확인한다.
1단계: 조합마다 λ 격자 RMSE (전체 기간).  2단계: 변형마다 최적 조합에서 하루 간격 5·7일 창 λ -> U.
실행: python src/calibrate_hdense.py [세대 ...]    결과: results/hdense/"""
import sys, itertools
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
import calibrate_full as cf
from calibrate_cap import layers, parabola
from calibrate_hconv import task as hconv_task, WINS
import calibrate_hconv as ch

OUT = Path(__file__).resolve().parents[1] / "results/hdense"; OUT.mkdir(parents=True, exist_ok=True)
HCI = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.3, 1.7, 2.1, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0]
HCO = [1.0, 1.5, 2.0, 3.0, 4.2, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0]
LAMS = np.round(np.arange(0.075, 0.1101, 0.0025), 4)   # 지난 결과 λ 0.088~0.097 둘레
VARIANTS = {"h": ([], 0.3), "h+offset0.3": (["Ti", "To"], 0.3), "h+offset1.0": (["Ti", "To"], 1.0)}
ch.LAMS = LAMS


def fit(Ak, qm, mask, offs, bound):
    cf.BOUND["Ti"] = cf.BOUND["To"] = bound
    return cf.fit(Ak, qm, mask, offs)


def task(args):
    """조합 하나: λ 격자마다 변형별 RMSE 만 돌려준다 (응답 행렬은 메모리 때문에 버림)."""
    unit, hci, hco = args
    d, mask = cf.data(unit); qm = d.q.values
    A, H = hconv_task((unit, hci, hco))
    out = []
    for v, (offs, bd) in VARIANTS.items():
        rm = np.array([fit(A[k], qm, mask, offs, bd)[1] for k in range(len(LAMS))])
        lam, r, edge = parabola(LAMS, rm)
        out.append(dict(unit=unit, hci=hci, hco=hco, variant=v, lam=lam, lam_edge=edge, rmse=r))
    return out


def run(unit, pool):
    combos = list(itertools.product(HCI, HCO))
    print(f"[{unit}] 대류계수 조합 {len(combos)} x λ {len(LAMS)}", flush=True)
    G = pd.DataFrame([r for rs in pool.map(task, [(unit, a, b) for a, b in combos]) for r in rs])
    G.to_csv(OUT / f"{unit}_grid.csv", index=False)
    d, mask = cf.data(unit); qm = d.q.values; n = len(qm); s1, wins = [], []
    best = {v: G[G.variant == v].loc[G[G.variant == v].rmse.idxmin()] for v in VARIANTS}
    res = dict(zip(VARIANTS, pool.map(hconv_task, [(unit, float(b.hci), float(b.hco)) for b in best.values()])))
    for v, (offs, bd) in VARIANTS.items():
        b = best[v]; A, H = res[v]; k = int(np.argmin(np.abs(LAMS - b.lam)))
        x, _ = fit(A[k], qm, mask, offs, bd); hi, ho = H[k]
        s1.append(dict(unit=unit, variant=v, hci=b.hci, hco=b.hco, hci_edge=b.hci in (HCI[0], HCI[-1]), hco_edge=b.hco in (HCO[0], HCO[-1]),
                       lam=b.lam, lam_edge=b.lam_edge, U_full=w.u_value(layers(1.0, b.lam), hi, ho), rmse=b.rmse,
                       dTi=x.get("Ti", 0.0), dTo=x.get("To", 0.0)))
        R = np.array([cf.model(A[j], x) - qm for j in range(len(LAMS))])
        for D in WINS:
            for s in range(0, n - D * 1440 + 1, 1440):
                sl = slice(s, s + D * 1440); m = mask[sl]
                if m.mean() < 0.5: continue
                lw, _, e = parabola(LAMS, (R[:, sl][:, m] ** 2).sum(1))
                wins.append(dict(unit=unit, variant=v, days=D, start=d.index[s], lam=lw, edge=e, U=w.u_value(layers(1.0, lw), hi, ho)))
        print(f"  {v:<12s} hci {b.hci:.1f} hco {b.hco:.1f} λ {b.lam:.4f} RMSE {b.rmse:.3f} dTi {x.get('Ti', 0):+.2f} dTo {x.get('To', 0):+.2f}", flush=True)
    pd.DataFrame(s1).to_csv(OUT / f"{unit}_stage1.csv", index=False); pd.DataFrame(wins).to_csv(OUT / f"{unit}_windows.csv", index=False)


def summarize(units):
    rows = []
    for u in units:
        W = pd.read_csv(OUT / f"{u}_windows.csv"); S1 = pd.read_csv(OUT / f"{u}_stage1.csv").set_index("variant")
        for (v, D), g in W.groupby(["variant", "days"], sort=False):
            rows.append(dict(unit=u, days=D, variant=v, U_mean=g.U.mean(), range_pct=100 * (g.U.max() - g.U.min()) / g.U.mean(),
                             **S1.loc[v, ["hci", "hco", "hci_edge", "hco_edge", "dTi", "dTo", "rmse"]].to_dict()))
    S = pd.DataFrame(rows); S.to_csv(OUT / "summary.csv", index=False); return S


def plot(units):
    """RMSE 지도 (hci x hco), 변형별."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "WenQuanYi Zen Hei"; plt.rcParams["axes.unicode_minus"] = False
    fig, axs = plt.subplots(len(units), len(VARIANTS), figsize=(15, 4.2 * len(units)), squeeze=False)
    for i, u in enumerate(units):
        G = pd.read_csv(OUT / f"{u}_grid.csv")
        for j, v in enumerate(VARIANTS):
            P = G[G.variant == v].pivot(index="hci", columns="hco", values="rmse"); ax = axs[i, j]
            im = ax.imshow(P.values, origin="lower", aspect="auto", cmap="viridis_r")
            ax.set_xticks(range(len(P.columns)), [f"{c:g}" for c in P.columns], fontsize=7)
            ax.set_yticks(range(len(P.index)), [f"{c:g}" for c in P.index], fontsize=7)
            r, c = np.unravel_index(np.nanargmin(P.values), P.shape); ax.plot(c, r, "r*", ms=12)
            ax.set_title(f"{u}호 {v}: 최소 RMSE {np.nanmin(P.values):.3f} (hci {P.index[r]:g}, hco {P.columns[c]:g})", fontsize=9)
            ax.set_xlabel("hco, W/m²K"); ax.set_ylabel("hci, W/m²K"); fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout(); fig.savefig(OUT / "fig_rmse_map.png", dpi=120)


if __name__ == "__main__":
    units = [a for a in sys.argv[1:] if not a.startswith("-")] or ["606", "607", "501"]
    if "--plot" not in sys.argv:
        with Pool(4) as pool:
            for u in units: run(u, pool)
    S = summarize(units); pd.set_option("display.width", 220); print(S.round(3).to_string(index=False)); plot(units)
