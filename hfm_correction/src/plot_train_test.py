"""학습·검증 그림: 첫 3일(12/21~12/23) 열류로만 상수를 정하고 측정 전체 열류를 예측.
선: 실측, 열류계법 U 로 역산한 λ 의 시뮬레이션, λ 보정 시뮬레이션, λ+오프셋 보정 시뮬레이션. 표시는 30분 평균.
실행: python src/plot_train_test.py    결과: results/train_test/fig_train3.png, pred_train3_<세대>.csv"""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
import calibrate_delta as cd
import make_voltra_delta as mv
import train_test as tt

plt.rcParams["font.family"] = "WenQuanYi Zen Hei"; plt.rcParams["axes.unicode_minus"] = False
OUT = tt.OUT; N, S0 = 3, 0
COL = {"meas": "#191919", "avg_sim": "#00b894", "lam": "#257de0", "off": "#f47230"}
NAME = {"meas": "실측", "avg_sim": "열류계법 U → λ 역산 시뮬레이션", "lam": "λ 보정 시뮬레이션", "off": "λ + 오프셋 보정 시뮬레이션"}

if __name__ == "__main__":
    with Pool(4) as p:
        res = p.map(mv.responses, [(u, l, True) for u in tt.UNITS for l in cd.LAMS])
    fig, ax = plt.subplots(len(tt.UNITS), 1, figsize=(13, 10.5), sharex=True)
    for a, u in zip(ax, tt.UNITS):
        rr = sorted([r for r in res if r[0] == u], key=lambda r: r[1])
        Rs = dict(lam=np.array([r[1] for r in rr]), R=[r[2] for r in rr], U=np.array([r[4] for r in rr]))
        d, mask, _ = mv.get(u, True); qm = d.q.values; n = len(qm); day = np.arange(n) * mv.DT / 86400
        dT = cd.smooth(d.Ti.values) - cd.smooth(d.To.values)
        train = mask & (day >= S0) & (day < S0 + N); test = mask & (day >= tt.TEST0)
        Ua = qm[train].sum() / dT[train].sum()
        Q = {"meas": qm}; info = {}
        Q["avg_sim"], info["avg_sim"] = tt.run_fixed(Rs, qm, train, float(np.interp(Ua, Rs["U"], Rs["lam"], left=-1, right=9)), True)
        for k in ("lam", "off"):
            Q[k], info[k] = tt.run(u, Rs, qm, train, test, k, True)
        df = pd.DataFrame({k: np.where(mask, v, np.nan) for k, v in Q.items()}, index=d.index)
        df.assign(train=train.astype(int), test=test.astype(int)).to_csv(OUT / f"pred_train3_{u}.csv", float_format="%.4f")
        h = df.resample("30min").mean()
        a.axvspan(d.index[0], d.index[0] + pd.Timedelta(days=N), color="#257de0", alpha=.08, lw=0)
        a.axvspan(d.index[0] + pd.Timedelta(days=tt.TEST0), d.index[-1], color="#f47230", alpha=.06, lw=0)
        for k in ("meas", "avg_sim", "lam", "off"):
            lab = NAME[k]
            if k != "meas":
                e = tt.score(Q[k], qm, test); lab += f"  U {info[k]['U']:.3f}, λ {info[k]['lam']:.4f}, 검증 RMSE {e['rmse']:.2f}"
                if k == "off": lab += f"  (c_i {info[k]['c_i']:+.2f}, c_o {info[k]['c_o']:+.2f} K)"
            a.plot(h.index, h[k], color=COL[k], lw=1.6 if k == "meas" else 1.2, label=lab, zorder=3 if k == "meas" else 2)
        top = np.nanmax(h.values)
        a.text(d.index[0] + pd.Timedelta(hours=3), top, "학습 3일", fontsize=9, color="#1757ac", va="top")
        a.text(d.index[0] + pd.Timedelta(days=tt.TEST0, hours=3), top, "검증 기간", fontsize=9, color="#b4501b", va="top")
        a.set_title(f"{u}호", fontsize=11, loc="left"); a.set_ylabel("열류 q, W/m²")
        a.grid(alpha=.25); a.legend(frameon=False, fontsize=8.5, loc="lower left", ncol=2)
        for s in ("top", "right"): a.spines[s].set_visible(False)
    ax[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d"))
    fig.suptitle("첫 3일(12/21~12/23) 열류로만 상수를 정하고 그대로 예측 (30분 평균, RMSE 는 1분 값·검증 기간)", fontsize=12)
    fig.tight_layout(); fig.savefig(OUT / "fig_train3.png", dpi=150)
    print("ok")
