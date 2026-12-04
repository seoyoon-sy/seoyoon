"""HFM 실측 열류 보정과 롤링 U 비교 (세대별 첫 7일).

1단계 (7일 전체): 단열재 λ, 온도 오프셋 δ(실내 환경온도에 더함, 범위 ±DMAX), 초기 상태(느린 모드 2개의 크기 a1, a2)를
                  실측 q 에 함께 맞춘다. λ 는 격자 탐색 + 포물선 보간, 나머지는 λ 마다 선형 최소제곱(δ 는 범위 제한).
2단계 (롤링):     δ, a1, a2 는 1단계 값으로 고정하고 구간마다 λ 만 맞춘다. 구간 U = 그 λ 벽체의 공기 대 공기 U
                  (표면 열전달계수는 7일 평균 대류 + 복사, 모든 구간 같은 값).
비교: ISO 평균법 / 동적 모델 보정 없음(δ = 0) / 동적 모델 보정(δ 맞춤).
실행: python src/calibrate.py [세대 번호, 기본 501]    결과: results/<세대>/
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import lsq_linear
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
from field_data import load

UNIT = sys.argv[1] if len(sys.argv) > 1 else "501"
SHEET, START, DAYS = f"{UNIT}호", "2022-12-21", 7
DT = 60.0
DMAX = 0.3                    # 온도 오프셋 범위 (온도계 사양 ±0.3 ℃, IAQVEC 2023 장비표)
SKIP_H = 3                    # 빠른 모드(시간상수 0.8 h 이하)가 사라질 때까지 맞춤에서 제외하는 시간
LAMS = np.linspace(0.05, 0.16, 45)
WIN_DAYS = [1, 2, 3]
STEP_MIN = 60
OUT = Path(__file__).resolve().parents[1] / f"results/{UNIT}"; OUT.mkdir(parents=True, exist_ok=True)

d = load(SHEET, START, DAYS)
Ti, To, qm = d.Ti.values, d.To.values, d.q.values
n = len(Ti); tmin = np.arange(n)
filled = d.ti_filled.values


def responses(lam):
    """λ 하나에 대한 기본 응답과 기저 응답들."""
    L = w.with_lambda(w.WALL_309, lam)
    base = w.simulate(L, Ti, To, dt=DT)
    q0 = base["q_in"]
    phi_d = w.simulate(L, Ti + 1.0, To, dt=DT)["q_in"] - q0          # 실내 환경온도 +1 K 의 효과
    hi, ho = base["hi_tot"].mean(), base["ho_tot"].mean()
    tau, V = w.modes(L, hi, ho)
    hrb = base["hri"].mean() / 0.9
    z = np.zeros(n)
    phis = [w.simulate(L, z, z, dt=DT, rad="linear", hrb=hrb, T_init=V[:, j])["q_in"] for j in (0, 1)]
    return dict(q0=q0, phi_d=phi_d, phis=phis, hi=hi, ho=ho, tau=tau[:2], L=L)


def fit_linear(R, mask, with_offset):
    """q0 + δ φd + a1 φ1 + a2 φ2 를 실측에 맞춤. 반환 (δ, a1, a2, rmse)"""
    y = (qm - R["q0"])[mask]
    cols = ([R["phi_d"]] if with_offset else []) + R["phis"]
    A = np.column_stack([c[mask] for c in cols])
    lb = ([-DMAX] if with_offset else []) + [-np.inf, -np.inf]
    ub = ([DMAX] if with_offset else []) + [np.inf, np.inf]
    s = lsq_linear(A, y, bounds=(lb, ub))
    x = list(s.x) if with_offset else [0.0] + list(s.x)
    return x[0], x[1], x[2], np.sqrt(np.mean((A @ s.x - y) ** 2))


def parabola_min(xs, ys):
    i = int(np.argmin(ys))
    if i == 0 or i == len(ys) - 1:
        return xs[i], ys[i]
    x0, x1, x2 = xs[i - 1:i + 2]; y0, y1, y2 = ys[i - 1:i + 2]
    den = (x0 - x1) * (x0 - x2) * (x1 - x2)
    A = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
    B = (x2 ** 2 * (y0 - y1) + x1 ** 2 * (y2 - y0) + x0 ** 2 * (y1 - y2)) / den
    xv = -B / (2 * A) if A > 0 else x1
    return float(np.clip(xv, x0, x2)), None


def run(variant_mask, tag):
    print(f"[{tag}] λ {len(LAMS)}개 계산 중")
    RS = [responses(l) for l in LAMS]
    base_mask = (tmin >= SKIP_H * 60) & variant_mask
    stage1, models = {}, {}
    for name, with_off in (("dyn_nocorr", False), ("dyn_corr", True)):
        fits = [fit_linear(R, base_mask, with_off) for R in RS]
        rm = np.array([f[3] for f in fits])
        lam_star, _ = parabola_min(LAMS, rm)
        Rs = responses(lam_star)
        dl, a1, a2, rmse = fit_linear(Rs, base_mask, with_off)
        U7 = w.u_value(Rs["L"], Rs["hi"], Rs["ho"])
        stage1[name] = dict(lam=lam_star, U=U7, delta=dl, a1=a1, a2=a2, rmse=rmse, hi=Rs["hi"], ho=Rs["ho"],
                            tau1_h=Rs["tau"][0] / 3600, tau2_h=Rs["tau"][1] / 3600)
        # 2단계용: λ 격자마다 고정된 δ, a 로 만든 모델 잔차
        models[name] = np.array([R["q0"] + dl * R["phi_d"] + a1 * R["phis"][0] + a2 * R["phis"][1] - qm for R in RS])
        print(f"  {name}: λ {lam_star:.4f}  U {U7:.3f}  δ {dl:+.3f}  a1 {a1:+.2f}  a2 {a2:+.2f}  RMSE {rmse:.3f}")
    hi, ho = stage1["dyn_corr"]["hi"], stage1["dyn_corr"]["ho"]
    U_of = lambda lam: w.u_value(w.with_lambda(w.WALL_309, lam), hi, ho)
    rows = []
    dT = Ti - To
    for Ld in WIN_DAYS:
        nw = Ld * 1440
        for s in range(0, n - nw + 1, STEP_MIN):
            sl = slice(s, s + nw)
            m = base_mask[sl]
            if m.mean() < 0.5:
                continue
            row = dict(days=Ld, start=d.index[s], U_iso=qm[sl].sum() / dT[sl].sum())
            for name, Rm in models.items():
                sse = (Rm[:, sl][:, m] ** 2).sum(1)
                lam_w, _ = parabola_min(LAMS, sse)
                row[f"lam_{name}"] = lam_w; row[f"U_{name}"] = U_of(lam_w)
            rows.append(row)
    roll = pd.DataFrame(rows)
    roll.to_csv(OUT / f"rolling_{tag}.csv", index=False)
    summ = []
    for Ld, g in roll.groupby("days"):
        for meth in ("U_iso", "U_dyn_nocorr", "U_dyn_corr"):
            u = g[meth].values
            summ.append(dict(variant=tag, days=Ld, method=meth[2:], n=len(u), mean=u.mean(), sd=u.std(),
                             cv_pct=100 * u.std() / u.mean(), min=u.min(), max=u.max()))
    s1 = pd.DataFrame(stage1).T.reset_index(names="method"); s1.insert(0, "variant", tag)
    return s1, pd.DataFrame(summ), roll, RS, models


if __name__ == "__main__":
    allm = np.ones(n, bool)
    s1a, sma, rolla, RS, models = run(allm, "all")
    if filled.any():
        s1b, smb, rollb, _, _ = run(~filled, "excl_filled")
        s1 = pd.concat([s1a, s1b]); sm = pd.concat([sma, smb])
    else:
        s1, sm = s1a, sma
    s1.to_csv(OUT / "stage1.csv", index=False); sm.to_csv(OUT / "rolling_summary.csv", index=False)
    pd.set_option("display.width", 200); pd.set_option("display.float_format", lambda x: f"{x:.4g}")
    print(s1.to_string(index=False)); print(sm.to_string(index=False))

    # 그림
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, matplotlib.dates as mdates
    fig, axs = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for ax, Ld in zip(axs, WIN_DAYS):
        g = rolla[rolla.days == Ld]
        ax.plot(g.start, g.U_iso, color="#888888", lw=1.3, label="ISO average")
        ax.plot(g.start, g.U_dyn_nocorr, color="#1f77b4", lw=1.6, label="dynamic, no correction")
        ax.plot(g.start, g.U_dyn_corr, color="#d62728", lw=1.6, label="dynamic, offset corrected")
        ax.set_ylabel(f"U, {Ld}-day window\nW/(m²K)"); ax.grid(alpha=.3)
    axs[0].legend(loc="upper right", frameon=False)
    axs[-1].set_xlabel("window start"); axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H:%M"))
    fig.suptitle(f"{UNIT}: rolling-window U (first 7 days, 1 h step)", y=0.995)
    fig.tight_layout(); fig.savefig(OUT / "fig_rolling_U.png", dpi=150)

    i = int(np.argmin(np.abs(LAMS - s1a.set_index("method").loc["dyn_corr", "lam"])))
    qfit = models["dyn_corr"][i] + qm
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(d.index, qm, color="#888888", lw=0.8, label="measured q (HFM)")
    ax.plot(d.index, qfit, color="#d62728", lw=1.0, label=f"model, λ grid {LAMS[i]:.4f}")
    ax.axvspan(d.index[0], d.index[SKIP_H * 60], color="#cccccc", alpha=.4, lw=0)
    if filled.any():
        ax.axvspan(d.index[filled][0], d.index[filled][-1], color="#ffdd99", alpha=.4, lw=0, label="Ti filled from Tsi")
    ax.set_ylabel("q, W/m²"); ax.legend(frameon=False, ncol=3, loc="upper right"); ax.grid(alpha=.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    fig.tight_layout(); fig.savefig(OUT / "fig_q_fit.png", dpi=150)
