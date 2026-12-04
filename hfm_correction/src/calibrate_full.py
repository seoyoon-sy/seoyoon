"""3단계: 전체 기간에서 불확도 범위 안의 보정값을 한 번 맞춰 고정하고, 5일·7일 창마다 U 를 구해 ISO 창별 U 와 비교.
(교수님 회의: 불확실한 입력을 열어 두고 실측 q 를 재현할 때까지 최적화 -> 창별 U 가 고르게 되는지로 검증)

1단계 (전체 기간 한 번): λ, 초기 모드 2개는 항상 맞춤. 보정 변수 조합(VARIANTS)마다:
    c       조적층 열용량 배율 (격자 CAPS)
    dTi,dTo 실내·실외 공기온도 센서 오프셋 (±0.3 K, 온도계 사양)
    dTri,dTro 실내·실외 복사온도가 공기온도와 다른 정도 (±RAD K, 가정한 범위)
    오프셋은 응답이 선형이라 λ, c 마다 범위 제한 선형 최소제곱으로 푼다(격자 전수 탐색 + 선형 -> 국소해 없음).
    열류계 감도는 맞추지 않음(U 에 그대로 곱해지는 오차, 불확도로만 보고). 대류계수는 기본값(U 영향 1 % 미만).
2단계 (창마다): 1단계 값(c, 오프셋, 초기 모드)을 고정하고 λ 만 맞춤 -> 창 U.
실행: python src/calibrate_full.py [세대 ...]    결과: results/full/"""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.optimize import lsq_linear
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
from field_data import load
from calibrate_cap import despike, layers, parabola

OUT = Path(__file__).resolve().parents[1] / "results/full"; OUT.mkdir(parents=True, exist_ok=True)
LAMS = np.round(np.arange(0.045, 0.1351, 0.0025), 4)
CAPS = np.round(np.arange(0.3, 1.31, 0.1), 2)
SKIP = 180
DSPEC, RAD = 0.3, 1.0
WINS, STEP = [5, 7], 1440          # 창 시작은 하루 간격
# 이름: (열용량을 맞추나, 열어 둘 오프셋들)
VARIANTS = {
    "none": (False, []),
    "offset": (False, ["Ti", "To"]),
    "cap": (True, []),
    "cap+offset": (True, ["Ti", "To"]),
    "all": (True, ["Ti", "To", "Tri", "Tro"]),
}
BOUND = dict(Ti=DSPEC, To=DSPEC, Tri=RAD, Tro=RAD)


def data(unit):
    d = load(f"{unit}호", "2022-12-21", None)
    d, _ = despike(d)
    mask = (np.arange(len(d)) >= SKIP) & ~d.ti_filled.values
    return d, mask


def task(args):
    """(세대, c): λ 격자마다 기본 응답 q0, 오프셋 응답 4개, 초기 모드 응답 2개 (float32)."""
    unit, cap = args
    d, _ = data(unit); Ti, To = d.Ti.values, d.To.values; n = len(Ti); z = np.zeros(n)
    A = np.zeros((len(LAMS), 7, n), np.float32); H = np.zeros((len(LAMS), 2))
    for k, lam in enumerate(LAMS):
        L = layers(cap, lam)
        b = w.simulate(L, Ti, To); q0 = b["q_in"]
        A[k, 0] = q0
        A[k, 1] = w.simulate(L, Ti + 1, To, Tri=Ti)["q_in"] - q0          # 실내 공기만 +1 K
        A[k, 2] = w.simulate(L, Ti, To + 1, Tro=To)["q_in"] - q0          # 실외 공기만 +1 K
        A[k, 3] = w.simulate(L, Ti, To, Tri=Ti + 1)["q_in"] - q0          # 실내 복사온도만 +1 K
        A[k, 4] = w.simulate(L, Ti, To, Tro=To + 1)["q_in"] - q0          # 실외 복사온도만 +1 K
        hi, ho = b["hi_tot"].mean(), b["ho_tot"].mean(); H[k] = hi, ho
        tau, V = w.modes(L, hi, ho); hrb = b["hri"].mean() / 0.9
        for j in (0, 1):
            A[k, 5 + j] = w.simulate(L, z, z, rad="linear", hrb=hrb, T_init=V[:, j])["q_in"]
    return A, H


OFFCOL = dict(Ti=1, To=2, Tri=3, Tro=4)


def fit(Ak, qm, mask, offs):
    cols = [OFFCOL[o] for o in offs] + [5, 6]
    M = np.column_stack([Ak[c][mask] for c in cols]).astype(float)
    lb = [-BOUND[o] for o in offs] + [-np.inf, -np.inf]; ub = [BOUND[o] for o in offs] + [np.inf, np.inf]
    y = (qm - Ak[0])[mask]; s = lsq_linear(M, y, bounds=(lb, ub), method="bvls")
    x = dict(zip(offs + ["a1", "a2"], s.x))
    return x, np.sqrt(np.mean((M @ s.x - y) ** 2))


def model(Ak, x):
    q = Ak[0].astype(float).copy()
    for o, c in OFFCOL.items():
        q += x.get(o, 0.0) * Ak[c]
    return q + x["a1"] * Ak[5] + x["a2"] * Ak[6]


def run(unit, pool):
    d, mask = data(unit); qm = d.q.values; dT = (d.Ti - d.To).values; n = len(qm)
    print(f"[{unit}] {d.index[0]:%m-%d %H:%M} ~ {d.index[-1]:%m-%d %H:%M}, n = {n}, 맞춤 제외 {int((~mask).sum())} 분", flush=True)
    res = pool.map(task, [(unit, c) for c in CAPS])
    i1 = int(np.argmin(np.abs(CAPS - 1.0)))
    s1, wins = [], []
    for vname, (fitcap, offs) in VARIANTS.items():
        cidx = range(len(CAPS)) if fitcap else [i1]
        best = None
        prof = []
        for ci in cidx:
            A, H = res[ci]
            rm = [fit(A[k], qm, mask, offs)[1] for k in range(len(LAMS))]
            lam, r, edge = parabola(LAMS, np.array(rm))
            prof.append((CAPS[ci], lam, r, edge))
            if best is None or r < best[2]:
                best = (ci, lam, r, edge)
        ci, lam, r, ledge = best
        if fitcap:                                   # c 는 격자 포물선으로 다듬되, 창 계산은 가장 가까운 격자의 응답을 쓴다
            c_s, _, cedge = parabola(CAPS, np.array([p[2] for p in prof]))
        else:
            c_s, cedge = 1.0, False
        A, H = res[ci]
        k = int(np.argmin(np.abs(LAMS - lam)))
        x, r_k = fit(A[k], qm, mask, offs)
        hi, ho = H[k]
        U7 = w.u_value(layers(CAPS[ci], lam), hi, ho)
        s1.append(dict(unit=unit, variant=vname, cap=CAPS[ci], cap_parabola=c_s, cap_edge=cedge, lam=lam, lam_edge=ledge,
                       U_full=U7, rmse=r, **{f"d{o}": x.get(o, 0.0) for o in OFFCOL}, a1=x["a1"], a2=x["a2"]))
        R = np.array([model(A[j], x) - qm for j in range(len(LAMS))])
        for D in WINS:
            nw = D * 1440
            for s in range(0, n - nw + 1, STEP):
                sl = slice(s, s + nw); m = mask[sl]
                if m.mean() < 0.5:
                    continue
                lw, _, e = parabola(LAMS, (R[:, sl][:, m] ** 2).sum(1))
                wins.append(dict(unit=unit, variant=vname, days=D, start=d.index[s], lam=lw, edge=e,
                                 U=w.u_value(layers(CAPS[ci], lw), hi, ho), valid_pct=100 * m.mean()))
        print(f"  {vname:<11s} c {CAPS[ci]:.1f} λ {lam:.4f} U {U7:.3f} RMSE {r:.3f}  " +
              " ".join(f"d{o} {x.get(o, 0):+.2f}" for o in OFFCOL), flush=True)
    s1 = pd.DataFrame(s1); W = pd.DataFrame(wins)
    s1.to_csv(OUT / f"{unit}_stage1.csv", index=False); W.to_csv(OUT / f"{unit}_windows.csv", index=False)
    return s1, W


def daily(df):
    """창 시작을 하루 간격만 남긴다 (예전 1 h 간격 결과도 같은 기준으로 비교)."""
    df = df.sort_values("start").reset_index(drop=True)
    t = (df.start - df.start.min()).dt.total_seconds() / 86400
    keep = sorted({int((t - k).abs().idxmin()) for k in range(int(t.max()) + 1) if (t - k).abs().min() < 0.5 / 24})
    return df.loc[keep]


def summarize(units):
    rows = []
    for u in units:
        W = pd.read_csv(OUT / f"{u}_windows.csv", parse_dates=["start"])
        W = pd.concat([daily(g) for _, g in W.groupby(["variant", "days"])])
        for D in WINS:
            iso = daily(pd.read_csv(Path(OUT).parent / f"iso_windows/{u}_{D}d.csv", parse_dates=["start"]))
            iso_ok = iso[iso.filled_pct == 0] if u == "501" else iso
            rows.append(dict(unit=u, days=D, method="ISO", n=len(iso), U_mean=iso.U.mean(), U_min=iso.U.min(), U_max=iso.U.max(),
                             range_pct=100 * (iso.U.max() - iso.U.min()) / iso.U.mean(), cv_pct=100 * iso.U.std() / iso.U.mean(),
                             cv_conv_pct=100 * iso[iso.converged].U.std() / iso[iso.converged].U.mean()))
            for v, g in W[W.days == D].groupby("variant", sort=False):
                rows.append(dict(unit=u, days=D, method=v, n=len(g), U_mean=g.U.mean(), U_min=g.U.min(), U_max=g.U.max(),
                                 range_pct=100 * (g.U.max() - g.U.min()) / g.U.mean(), cv_pct=100 * g.U.std() / g.U.mean(),
                                 cv_conv_pct=np.nan))
    S = pd.DataFrame(rows); S.to_csv(OUT / "summary.csv", index=False)
    return S


def plot(units):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.dates as mdates
    cols = {"ISO": "#888888", "none": "#1f77b4", "offset": "#9467bd", "cap": "#d62728", "cap+offset": "#ff7f0e", "all": "#2ca02c"}
    fig, axs = plt.subplots(len(units), len(WINS), figsize=(13, 3.3 * len(units)), squeeze=False)
    for i, u in enumerate(units):
        W = pd.read_csv(OUT / f"{u}_windows.csv", parse_dates=["start"])
        W = pd.concat([daily(g) for _, g in W.groupby(["variant", "days"], sort=False)])
        for j, D in enumerate(WINS):
            ax = axs[i, j]
            iso = daily(pd.read_csv(Path(OUT).parent / f"iso_windows/{u}_{D}d.csv", parse_dates=["start"]))
            ax.plot(iso.start, iso.U, "o-", color=cols["ISO"], lw=1.5, ms=4, label="ISO average")
            for v, g in W[W.days == D].groupby("variant", sort=False):
                ax.plot(g.start, g.U, "o-", color=cols[v], lw=1.2, ms=3, label=f"dynamic: {v}")
            ax.set_title(f"{u}, {D}-day windows", fontsize=10); ax.grid(alpha=.3)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
            if j == 0: ax.set_ylabel("U, W/(m²K)")
    axs[0, 0].legend(frameon=False, fontsize=7, ncol=2)
    fig.suptitle("Window U over the full period: ISO vs dynamic model with corrections fixed from one full-period fit")
    fig.tight_layout(); fig.savefig(OUT / "fig_full_windows.png", dpi=150)


if __name__ == "__main__":
    units = [a for a in sys.argv[1:] if not a.startswith("-")] or ["606", "607", "501"]
    if "--plot" not in sys.argv:
        with Pool(4) as pool:
            for u in units:
                run(u, pool)
    S = summarize(units)
    pd.set_option("display.width", 220); print(S.round(3).to_string(index=False))
    plot(units)
