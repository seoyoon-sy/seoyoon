"""오차가 큰 사건 구간 확대: 온도(Ti, To, 실측 Tsi, 모델 Tsi)와 열류(실측, 모델), 그리고 실측으로 거꾸로 구한 실내 표면계수.
모델 열류: results/smooth 의 30분 평탄화 + 대류계수 + 오프셋.  모델 Tsi: 기본 대류계수, 'none' λ.
실행: python src/plot_events.py    결과: results/events/fig_event_<세대>_<날짜>.png"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
import calibrate_full as cf
from calibrate_cap import layers
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.dates as mdates
plt.rcParams["font.family"] = "WenQuanYi Zen Hei"; plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "results/events"; OUT.mkdir(parents=True, exist_ok=True)
EVENTS = [("606", "2022-12-21 06:00", "2022-12-22 06:00"), ("607", "2022-12-21 06:00", "2022-12-22 06:00"),
          ("607", "2022-12-29 18:00", "2022-12-31 00:00"), ("606", "2022-12-29 18:00", "2022-12-31 00:00")]


def one(unit, a, b, Z):
    d, mask = cf.data(unit); t = d.index
    lam = float(pd.read_csv(ROOT / f"results/hconv/{unit}_stage1.csv").set_index("variant").loc["none", "lam"])
    sim = w.simulate(layers(1.0, lam), d.Ti.values, d.To.values)
    k = (t >= a) & (t < b); tk = t[k]
    sm = lambda y: pd.Series(y[k], index=tk).rolling(10, center=True, min_periods=1).mean()
    fig, ax = plt.subplots(3, 1, figsize=(13, 9.5), sharex=True)
    ax[0].plot(tk, d.Ti.values[k], color="#C4541F", lw=1, label="실내 공기 Ti")
    ax[0].plot(tk, d.Tsi.values[k], color="#2F64A8", lw=1, label="실내 표면 Tsi (실측)")
    ax[0].plot(tk, sim["Tsi"][k], color="#2F64A8", lw=1, ls="--", label="실내 표면 Tsi (모델)")
    ax0b = ax[0].twinx(); ax0b.plot(tk, d.To.values[k], color="#888", lw=1, label="복도 To (오른쪽 축)"); ax0b.set_ylabel("To, °C")
    ax[0].set_ylabel("°C"); ax[0].set_title(f"{unit}호 {a[5:16]} ~ {b[5:16]}: 온도", fontsize=11)
    h1, l1 = ax[0].get_legend_handles_labels(); h2, l2 = ax0b.get_legend_handles_labels(); ax[0].legend(h1 + h2, l1 + l2, frameon=False, fontsize=8.5, loc="best")
    ax[1].plot(tk, sm(d.q.values), color="#555", lw=1.1, label="실측 열류 (10분 평균)")
    ax[1].plot(tk, Z[f"{unit}_30_h+offset"][k], color="#C4541F", lw=1.1, label="모델 열류")
    ax[1].set_ylabel("q, W/m²"); ax[1].set_title("열류", fontsize=11); ax[1].legend(frameon=False, fontsize=8.5, loc="best")
    dT = d.Ti.values - d.Tsi.values
    hm = np.where(np.abs(dT) > 0.3, d.q.values / np.where(dT == 0, np.nan, dT), np.nan)
    ax[2].plot(tk, sm(hm), color="#555", lw=1.1, label="실측 q / (Ti - Tsi)")
    ax[2].plot(tk, sim["hi_tot"][k], color="#C4541F", lw=1.1, label="모델 실내 표면계수 (대류 + 복사)")
    ax[2].set_ylabel("W/m²K"); ax[2].set_ylim(0, 15); ax[2].set_title("실내 표면계수: 실측에서 거꾸로 구한 값과 모델", fontsize=11)
    ax[2].legend(frameon=False, fontsize=8.5, loc="best")
    for x in ax:
        x.grid(alpha=.3)
    ax[2].xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H시"))
    fig.tight_layout(); fig.savefig(OUT / f"fig_event_{unit}_{a[5:7]}{a[8:10]}.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    Z = np.load(ROOT / "results/smooth/models.npz")
    for e in EVENTS:
        one(*e, Z)
