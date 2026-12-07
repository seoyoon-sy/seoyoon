"""조정 안 함(none) 과 대류계수+오프셋(h+offset) 모델 열류를 실측과 겹쳐 그린다.
값은 results/hconv/<세대>_stage1.csv 의 1단계 결과(λ, hci, hco)를 쓰고, 오프셋과 초기 모드는 다시 맞춘다.
실행: python src/plot_compare.py [세대 ...]    결과: results/hconv/fig_compare_<세대>.png"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
import calibrate_full as cf
from calibrate_cap import layers
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.dates as mdates
plt.rcParams["font.family"] = "WenQuanYi Zen Hei"; plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).resolve().parents[1] / "results/hconv"


def columns(Ti, To, lam, hci, hco):
    """calibrate_hconv.task 와 같은 7열 응답 (λ 하나)."""
    n = len(Ti); z = np.zeros(n); A = np.zeros((7, n)); L = layers(1.0, lam)
    b = w.simulate(L, Ti, To, hci=hci, hco=hco); A[0] = b["q_in"]
    A[1] = w.simulate(L, Ti + 1, To, Tri=Ti, hci=hci, hco=hco)["q_in"] - A[0]
    A[2] = w.simulate(L, Ti, To + 1, Tro=To, hci=hci, hco=hco)["q_in"] - A[0]
    hi, ho = b["hi_tot"].mean(), b["ho_tot"].mean(); tau, V = w.modes(L, hi, ho); hrb = b["hri"].mean() / 0.9
    for j in (0, 1):
        A[5 + j] = w.simulate(L, z, z, hci=hci, hco=hco, rad="linear", hrb=hrb, T_init=V[:, j])["q_in"]
    return A, w.u_value(L, hi, ho)


def shade(ax, d):
    """Ti 를 채운 구간(실측 아님, 맞춤 제외) 음영. 축 범위는 그대로 둔다."""
    if d.ti_filled.any():
        t = d.index[d.ti_filled.values]; lo, hi = ax.get_xlim()
        a, b = max(mdates.date2num(t[0]), lo), min(mdates.date2num(t[-1]), hi)
        if a < b:
            ax.axvspan(a, b, color="#F2C94C", alpha=.3, lw=0, label="Ti 실측 없음 (Tsi+1.5로 채운 값), 맞춤 제외")
        ax.set_xlim(lo, hi)


def one(unit):
    d, mask = cf.data(unit); Ti, To, qm = d.Ti.values, d.To.values, d.q.values
    S = pd.read_csv(OUT / f"{unit}_stage1.csv").set_index("variant")
    runs = {}
    for v, offs in (("none", []), ("h+offset", ["Ti", "To"])):
        r = S.loc[v]; A, U = columns(Ti, To, r.lam, r.hci, r.hco)
        x, rmse = cf.fit(A, qm, mask, offs); runs[v] = (cf.model(A, x), U, rmse, r, x)
    t = d.index; sm = lambda y: pd.Series(y, index=t).rolling(60, center=True, min_periods=1).mean().values
    fig, ax = plt.subplots(3, 1, figsize=(13, 10), gridspec_kw=dict(height_ratios=[1.2, 1.2, 1]))
    sty = {"none": ("#2F64A8", "조정 안 함"), "h+offset": ("#C4541F", "대류계수 + 온도차 오프셋")}
    # 1) 전체 기간 (1시간 평균)
    ax[0].plot(t, sm(qm), color="#555", lw=1.0, label="실측 (1시간 평균)")
    for v, (q, U, rmse, r, x) in runs.items():
        c, name = sty[v]
        ax[0].plot(t, sm(q), color=c, lw=1.0, label=f"{name}: hci {r.hci:g}, hco {r.hco:g}, U {U:.3f}, RMSE {rmse:.3f}")
    ax[0].set_title(f"{unit}호 전체 기간 열류 (1시간 평균)", fontsize=11)
    # 2) 확대 2일 (1분 값)
    s = t[0].normalize() + pd.Timedelta(days=4); e = s + pd.Timedelta(days=2); k = (t >= s) & (t < e)
    ax[1].plot(t[k], qm[k], color="#999", lw=0.6, label="실측 (1분)")
    for v, (q, *_ ) in runs.items():
        ax[1].plot(t[k], q[k], color=sty[v][0], lw=1.1, label=sty[v][1])
    ax[1].set_title(f"확대: {s:%m/%d} ~ {e:%m/%d} (1분 값)", fontsize=11)
    # 3) 오차 (모델 - 실측, 1시간 평균)
    for v, (q, *_ ) in runs.items():
        res = np.where(mask, q - qm, np.nan)
        rr = pd.Series(res, index=t).rolling(60, center=True, min_periods=30).mean()
        ax[2].plot(t, rr, color=sty[v][0], lw=1.0, label=f"{sty[v][1]}: 1시간 평균 오차의 표준편차 {np.nanstd(rr):.3f}")
    ax[2].axhline(0, color="k", lw=0.6); ax[2].set_title("오차 = 모델 - 실측 (1시간 평균)", fontsize=11)
    for a in ax:
        shade(a, d)
    for a in ax:
        a.set_ylabel("q, W/m²"); a.grid(alpha=.3); a.legend(frameon=False, fontsize=8.5, loc="best")
    for a in (ax[0], ax[2]):
        a.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H시"))
    fig.tight_layout(); fig.savefig(OUT / f"fig_compare_{unit}.png", dpi=130); plt.close(fig)
    for v, (q, U, rmse, r, x) in runs.items():
        print(unit, v, f"RMSE {rmse:.3f}", {kk: round(float(vv), 3) for kk, vv in x.items()})


if __name__ == "__main__":
    for u in sys.argv[1:] or ["606", "607", "501"]:
        one(u)
