"""원본 온도 입력과 평탄화한 온도 입력의 모델 열류 비교 (대류계수+오프셋 기준).
실행: python src/plot_smooth.py [평탄화 분]    결과: results/smooth/fig_smooth_<세대>.png"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import calibrate_full as cf
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.dates as mdates
plt.rcParams["font.family"] = "WenQuanYi Zen Hei"; plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).resolve().parents[1] / "results/smooth"


def shade(ax, d):
    """Ti 를 채운 구간(실측 아님, 맞춤 제외) 음영. 축 범위는 그대로 둔다."""
    if d.ti_filled.any():
        t = d.index[d.ti_filled.values]; lo, hi = ax.get_xlim()
        a, b = max(mdates.date2num(t[0]), lo), min(mdates.date2num(t[-1]), hi)
        if a < b:
            ax.axvspan(a, b, color="#F2C94C", alpha=.3, lw=0, label="Ti 실측 없음 (Tsi+1.5로 채운 값), 맞춤 제외")
        ax.set_xlim(lo, hi)


def one(unit, m, Z, S):
    d, mask = cf.data(unit); qm = d.q.values; t = d.index
    s = t[0].normalize() + pd.Timedelta(days=4); e = s + pd.Timedelta(days=2); k = (t >= s) & (t < e)
    sty = {0: ("#2F64A8", "원본 온도 입력"), m: ("#C4541F", f"온도 {m}분 평탄화")}
    fig, ax = plt.subplots(3, 1, figsize=(13, 10))
    ax[0].plot(t[k], d.Ti.values[k], color="#999", lw=0.8, label="실내 공기온도 원본")
    ax[0].plot(t[k], cf_flat(d.Ti.values, m)[k], color="#C4541F", lw=1.2, label=f"{m}분 평탄화")
    ax[0].set_ylabel("Ti, °C"); ax[0].set_title(f"{unit}호 실내 공기온도: 0.1 K 깜빡임", fontsize=11)
    ax[1].plot(t[k], qm[k], color="#bbb", lw=0.6, label="실측 열류 (1분)")
    for mm in (0, m):
        r = S[(S.unit == int(unit)) & (S.smooth == mm) & (S.variant == "h+offset")].iloc[0]
        ax[1].plot(t[k], Z[f"{unit}_{mm}_h+offset"][k], color=sty[mm][0], lw=1.1,
                   label=f"{sty[mm][1]}: RMSE {r.rmse:.3f}, 1분 변화 표준편차 {r.model_step_std:.3f}")
    ax[1].set_ylabel("q, W/m²"); ax[1].set_title(f"확대: {s:%m/%d} ~ {e:%m/%d} (1분 값, 대류계수 + 오프셋)", fontsize=11)
    for mm in (0, m):
        res = np.where(mask, Z[f"{unit}_{mm}_h+offset"] - qm, np.nan)
        rr = pd.Series(res, index=t).rolling(60, center=True, min_periods=30).mean()
        ax[2].plot(t, rr, color=sty[mm][0], lw=1.0, label=f"{sty[mm][1]}: 1시간 평균 오차 표준편차 {np.nanstd(rr):.3f}")
    ax[2].axhline(0, color="k", lw=0.6); ax[2].set_ylabel("q, W/m²"); ax[2].set_title("오차 = 모델 - 실측 (1시간 평균)", fontsize=11)
    for a in ax:
        shade(a, d)
    for a in ax:
        a.grid(alpha=.3); a.legend(frameon=False, fontsize=8.5, loc="best")
    ax[0].xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H시")); ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H시"))
    ax[2].xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    fig.tight_layout(); fig.savefig(OUT / f"fig_smooth_{unit}.png", dpi=130); plt.close(fig)


def cf_flat(x, m):
    return pd.Series(x).rolling(m, center=True, min_periods=1).mean().values


if __name__ == "__main__":
    m = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    Z = np.load(OUT / "models.npz"); S = pd.read_csv(OUT / "summary.csv")
    for u in ["606", "607", "501"]:
        one(u, m, Z, S)
