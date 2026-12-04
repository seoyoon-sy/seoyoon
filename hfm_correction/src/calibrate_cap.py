"""열용량 보정: 1단계 보정 변수를 온도 오프셋 대신 조적층 열용량 배율 c 로 바꾼 버전 (세대별 첫 7일).

1단계 (7일 전체): 단열재 λ, 열용량 배율 c (단열재를 뺀 모든 층의 ρ 에 곱함), 초기 상태(느린 모드 2개 a1, a2)를 실측 q 에 맞춘다.
                  c 격자마다 λ 격자 + 포물선으로 최소 RMSE 를 구하고(a1, a2 는 선형 최소제곱), 그 프로파일에서 c 를 포물선으로 정한다.
                  온도 오프셋은 0 (데이터로 정해지지 않음, results/bc_profile 참고). 센서 ±0.3 K 는 U 불확도로만 보고.
2단계 (롤링):     c, a1, a2 를 1단계 값으로 고정하고 구간마다 λ 만 맞춘다. 구간 U = 그 λ 벽체의 공기 대 공기 U.
비교: ISO 평균법 / 동적 보정 없음(c = 1) / 동적 열용량 보정(c 맞춤).
실행: python src/calibrate_cap.py [세대 ...]  (기본 501, 606, 607)    결과: results/<세대>/cap_*, results/capacity/"""
import sys
from pathlib import Path
from dataclasses import replace
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.optimize import lsq_linear
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
from field_data import load

START, DAYS = "2022-12-21", 7
SKIP = 180                                  # 첫 3 h 는 맞춤에서 제외 (빠른 모드)
LAMS = np.linspace(0.04, 0.16, 37)
CAPS = np.round(np.arange(0.2, 1.61, 0.1), 2)
WIN_DAYS = [1, 2, 3]
STEP_MIN = 60
DSPEC = 0.3                                 # 온도계 사양 ±0.3 ℃ -> U 불확도
ROOT = Path(__file__).resolve().parents[1] / "results"


DESPIKE = True                              # 짧은 튐(환기, 현장 방문) 보간
SPIKE_TH = dict(q=1.5, Ti=0.4, To=0.4)      # 61분 이동 중앙값에서 이만큼 벗어나면 튐 (W/m2, K)
SPIKE_GAP, SPIKE_PAD = 10, 10               # 10분 안의 튐은 한 사건으로 묶고, 앞뒤 10분 여유를 둔다


def despike(d):
    """q, Ti, To 각각 튄 구간(+앞뒤 여유)을 직선 보간. 반환: 보간한 자료, 사건 목록."""
    d = d.copy(); ev = []
    for c, th in SPIKE_TH.items():
        x = d[c]; dev = x - x.rolling(61, center=True, min_periods=10).median()
        idx = np.where((dev.abs() > th).values)[0]
        if not len(idx): continue
        bad = np.zeros(len(x), bool)
        for g in np.split(idx, np.where(np.diff(idx) > SPIKE_GAP)[0] + 1):
            a, b = max(g[0] - SPIKE_PAD, 0), min(g[-1] + SPIKE_PAD, len(x) - 1); bad[a:b + 1] = True
            ev.append(dict(col=c, start=d.index[a], end=d.index[b], minutes=b - a + 1, peak=dev.iloc[g].abs().max()))
        y = x.values.copy(); k = np.arange(len(y)); y[bad] = np.interp(k[bad], k[~bad], y[~bad])
        d[c] = y; d[f"{c}_interp"] = bad
    return d, pd.DataFrame(ev)


def data(unit):
    d = load(f"{unit}호", START, DAYS)
    if DESPIKE:
        d, _ = despike(d)
    mask = (np.arange(len(d)) >= SKIP) & ~d.ti_filled.values
    return d, mask


def layers(cap, lam):
    return w.with_lambda([L if L.name == w.INSULATION else replace(L, rho=L.rho * cap) for L in w.WALL_309], lam)


def responses(args):
    """(세대, c) 에 대해 λ 격자 전체의 기본 응답, 초기 모드 응답, 실내 +1 K 응답."""
    unit, cap = args
    d, _ = data(unit); Ti, To = d.Ti.values, d.To.values; n = len(Ti); z = np.zeros(n)
    out = dict(q0=[], ph=[], phd=[], hi=[], ho=[])
    for lam in LAMS:
        L = layers(cap, lam)
        b = w.simulate(L, Ti, To)
        hi, ho = b["hi_tot"].mean(), b["ho_tot"].mean()
        tau, V = w.modes(L, hi, ho); hrb = b["hri"].mean() / 0.9
        out["q0"].append(b["q_in"]); out["hi"].append(hi); out["ho"].append(ho)
        out["ph"].append([w.simulate(L, z, z, rad="linear", hrb=hrb, T_init=V[:, j])["q_in"] for j in (0, 1)])
        out["phd"].append(w.simulate(L, Ti + 1.0, To)["q_in"] - b["q_in"])
    return {k: np.array(v) for k, v in out.items()}


def fit_modes(R, i, qm, mask):
    A = np.column_stack([p[mask] for p in R["ph"][i]]); y = (qm - R["q0"][i])[mask]
    s = lsq_linear(A, y)
    return s.x, np.sqrt(np.mean((A @ s.x - y) ** 2))


def parabola(xs, ys):
    i = int(np.argmin(ys))
    if i in (0, len(xs) - 1):
        return float(xs[i]), float(ys[i]), True
    c = np.polyfit(xs[i - 1:i + 2], ys[i - 1:i + 2], 2)
    if c[0] <= 0:
        return float(xs[i]), float(ys[i]), False
    x = float(np.clip(-c[1] / (2 * c[0]), xs[i - 1], xs[i + 1]))
    return x, float(np.polyval(c, x)), False


def stage1(R, qm, mask):
    """λ 격자에서 초기 모드를 맞춘 RMSE -> 포물선 λ*. 반환 λ*, RMSE*, 끝 여부, λ 격자 RMSE."""
    rm = np.array([fit_modes(R, i, qm, mask)[1] for i in range(len(LAMS))])
    lam, r, edge = parabola(LAMS, rm)
    return lam, r, edge, rm


def U_of(cap, lam, hi, ho):
    return w.u_value(layers(cap, lam), hi, ho)


def run(unit, pool):
    out = ROOT / unit; out.mkdir(parents=True, exist_ok=True)
    d, mask = data(unit); Ti, To, qm = d.Ti.values, d.To.values, d.q.values; n = len(qm)
    print(f"[{unit}] n = {n}, 열용량 격자 {len(CAPS)} x λ 격자 {len(LAMS)}")
    Rs = pool.map(responses, [(unit, c) for c in CAPS])
    prof = []
    for c, R in zip(CAPS, Rs):
        lam, r, edge, _ = stage1(R, qm, mask)
        prof.append(dict(cap=c, lam=lam, rmse=r, lam_edge=edge,
                         U=U_of(c, lam, np.interp(lam, LAMS, R["hi"]), np.interp(lam, LAMS, R["ho"]))))
    prof = pd.DataFrame(prof); prof.insert(0, "unit", unit)
    prof.to_csv(out / "cap_profile.csv", index=False)
    cap_s, _, cap_edge = parabola(CAPS, prof.rmse.values)
    R_s = responses((unit, cap_s))
    R_1 = Rs[int(np.argmin(np.abs(CAPS - 1.0)))]
    models, s1 = {}, []
    for name, cap, R in (("dyn_nocorr", 1.0, R_1), ("dyn_cap", cap_s, R_s)):
        lam, r, edge, _ = stage1(R, qm, mask)
        i = int(np.argmin(np.abs(LAMS - lam)))
        # λ* 에서 초기 모드를 다시 맞춘다 (λ 격자 사이 값은 선형 보간한 응답으로)
        j = min(max(int(np.searchsorted(LAMS, lam)), 1), len(LAMS) - 1); t = (lam - LAMS[j - 1]) / (LAMS[j] - LAMS[j - 1])
        Ri = {k: (1 - t) * R[k][j - 1] + t * R[k][j] for k in ("q0", "ph", "phd", "hi", "ho")}
        a, r = fit_modes({"q0": [Ri["q0"]], "ph": [Ri["ph"]]}, 0, qm, mask)
        hi, ho = Ri["hi"], Ri["ho"]
        U7 = U_of(cap, lam, hi, ho)
        # 오프셋 ±0.3 K 일 때 U (λ 다시 맞춤): 실내 +1 K 응답으로 선형 근사
        Ud = {}
        for sgn in (-1, 1):
            rr = []
            for k in range(len(LAMS)):
                A = np.column_stack([p[mask] for p in R["ph"][k]]); y = (qm - R["q0"][k] - sgn * DSPEC * R["phd"][k])[mask]
                s = lsq_linear(A, y); rr.append(np.sqrt(np.mean((A @ s.x - y) ** 2)))
            ld, _, _ = parabola(LAMS, np.array(rr)); Ud[sgn] = U_of(cap, ld, hi, ho)
        s1.append(dict(unit=unit, method=name, cap=cap, cap_at_edge=cap_edge if name == "dyn_cap" else False,
                       lam=lam, lam_at_edge=edge, U=U7, U_off_m03=Ud[-1], U_off_p03=Ud[1], a1=a[0], a2=a[1],
                       rmse=r, hi=hi, ho=ho, tau1_h=w.modes(layers(cap, lam), hi, ho)[0][0] / 3600))
        models[name] = (cap, hi, ho, np.array([R["q0"][k] + a[0] * R["ph"][k][0] + a[1] * R["ph"][k][1] - qm
                                               for k in range(len(LAMS))]))
        print(f"  {name}: c {cap:.3f}  λ {lam:.4f}  U {U7:.3f} (오프셋 ±0.3 K: {Ud[-1]:.3f} ~ {Ud[1]:.3f})  RMSE {r:.3f}")
    s1 = pd.DataFrame(s1); s1.to_csv(out / "cap_stage1.csv", index=False)

    rows, dT = [], Ti - To
    for Ld in WIN_DAYS:
        nw = Ld * 1440
        for s in range(0, n - nw + 1, STEP_MIN):
            sl = slice(s, s + nw); m = mask[sl]
            if m.mean() < 0.5:
                continue
            row = dict(unit=unit, days=Ld, start=d.index[s], U_iso=qm[sl].sum() / dT[sl].sum())
            for name, (cap, hi, ho, Rm) in models.items():
                sse = (Rm[:, sl][:, m] ** 2).sum(1)
                lam_w, _, edge = parabola(LAMS, sse)
                row[f"lam_{name}"] = lam_w; row[f"U_{name}"] = U_of(cap, lam_w, hi, ho); row[f"edge_{name}"] = edge
            rows.append(row)
    roll = pd.DataFrame(rows); roll.to_csv(out / "cap_rolling.csv", index=False)
    summ = []
    for Ld, g in roll.groupby("days"):
        t = (g.start - g.start.iloc[0]).dt.total_seconds().values / 86400
        for meth in ("U_iso", "U_dyn_nocorr", "U_dyn_cap"):
            u = g[meth].values
            summ.append(dict(unit=unit, days=Ld, method=meth[2:], n=len(u), mean=u.mean(), sd=u.std(),
                             cv_pct=100 * u.std() / u.mean(), min=u.min(), max=u.max(),
                             slope_per_day=np.polyfit(t, u, 1)[0] if len(u) > 2 else np.nan))
    summ = pd.DataFrame(summ); summ.to_csv(out / "cap_rolling_summary.csv", index=False)
    plot(unit, out, d, mask, prof, s1, roll, models)
    return prof, s1, summ


def plot(unit, out, d, mask, prof, s1, roll, models):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.dates as mdates
    qm = d.q.values
    fig = plt.figure(figsize=(12, 10)); gs = fig.add_gridspec(4, 2, height_ratios=[1, 1, 1, 1.1])
    ax = fig.add_subplot(gs[0, 0]); ax.plot(prof.cap, prof.rmse, "o-", ms=3)
    c = s1.set_index("method").loc["dyn_cap", "cap"]; ax.axvline(c, color="#d62728", ls="--", lw=1)
    ax.axvline(1, color="#888888", ls=":", lw=1); ax.set_xlabel("masonry heat-capacity scale c"); ax.set_ylabel("7-day q RMSE, W/m²")
    ax.grid(alpha=.3); ax.set_title(f"stage 1 profile (c* = {c:.2f})", fontsize=10)
    ax = fig.add_subplot(gs[0, 1]); ax.plot(prof.cap, prof.U, "o-", ms=3, color="#d62728")
    ax.axvline(c, color="#d62728", ls="--", lw=1); ax.axvline(1, color="#888888", ls=":", lw=1)
    ax.set_xlabel("masonry heat-capacity scale c"); ax.set_ylabel("7-day U, W/(m²K)"); ax.grid(alpha=.3)
    for k, Ld in enumerate(WIN_DAYS):
        ax = fig.add_subplot(gs[1 + k // 2 if k < 2 else 2, k % 2] if k < 2 else gs[2, 0])
        g = roll[roll.days == Ld]
        ax.plot(g.start, g.U_iso, color="#888888", lw=1.2, label="ISO average")
        ax.plot(g.start, g.U_dyn_nocorr, color="#1f77b4", lw=1.5, label="dynamic, c = 1")
        ax.plot(g.start, g.U_dyn_cap, color="#d62728", lw=1.5, label=f"dynamic, c = {c:.2f}")
        ax.set_ylabel(f"U, {Ld}-day window"); ax.grid(alpha=.3); ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
        if k == 0: ax.legend(frameon=False, fontsize=8)
    ax = fig.add_subplot(gs[2, 1]); ax.axis("off")
    sm = pd.read_csv(out / "cap_rolling_summary.csv")
    txt = "rolling U  (CV %, slope /day)\n" + "\n".join(
        f"{r.days}-day  {r.method:<11s} mean {r['mean']:.3f}  CV {r.cv_pct:5.2f}  slope {r.slope_per_day:+.4f}"
        for _, r in sm.iterrows())
    ax.text(0, 1, txt, va="top", family="monospace", fontsize=8)
    ax = fig.add_subplot(gs[3, :])
    ax.plot(d.index, qm, color="#bbbbbb", lw=0.7, label="measured q")
    for name, col in (("dyn_nocorr", "#1f77b4"), ("dyn_cap", "#d62728")):
        cap, hi, ho, Rm = models[name]; lam = s1.set_index("method").loc[name, "lam"]
        i = int(np.argmin(np.abs(LAMS - lam)))
        ax.plot(d.index, Rm[i] + qm, color=col, lw=0.9, label=f"{name} (c {cap:.2f}, λ grid {LAMS[i]:.3f})")
    ax.axvspan(d.index[0], d.index[SKIP], color="#cccccc", alpha=.5, lw=0)
    if d.ti_filled.any():
        ax.axvspan(d.index[d.ti_filled.values][0], d.index[d.ti_filled.values][-1], color="#ffdd99", alpha=.4, lw=0)
    ax.set_ylabel("q, W/m²"); ax.legend(frameon=False, fontsize=8, ncol=3); ax.grid(alpha=.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    fig.suptitle(f"{unit}: heat-capacity calibration (stage 1: λ + c + initial state; stage 2: λ per window)")
    fig.tight_layout(); fig.savefig(out / "fig_cap_calibration.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    units = sys.argv[1:] or ["501", "606", "607"]     # 1204 제외 (README)
    P, S, M = [], [], []
    with Pool(4) as pool:
        for u in units:
            p, s, m = run(u, pool); P.append(p); S.append(s); M.append(m)
    out = ROOT / "capacity"; out.mkdir(exist_ok=True)
    tag = "" if len(units) == 3 else "_" + "_".join(units)
    S = pd.concat(S); M = pd.concat(M)
    S.to_csv(out / f"stage1{tag}.csv", index=False); M.to_csv(out / f"rolling_summary{tag}.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.float_format", lambda x: f"{x:.4g}")
    print(S.drop(columns=["hi", "ho", "a1", "a2"]).to_string(index=False))
    print(M.to_string(index=False))
