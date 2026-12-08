"""같은 그림 틀로 세 가지 비교 (607 등): (1) 처음 방식: 원본 1분 온도 + 실내 상수 오프셋 (튀는 값 보정 없음)
(2) 튀는 값 보정 + 30분 평탄화 + 실내외 상수 오프셋  (3) (2) + 실내 시계열 보정 δ(t).
λ 는 각 방식에서 전체 기간 최적. 실행: python src/plot_offset_vs_delta.py [세대]   결과: results/compare_offset/"""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
import calibrate_full as cf
import calibrate_delta as cd
import make_voltra_delta as mv
from calibrate_delta_out import solve
from calibrate_cap import layers, parabola
from field_data import load
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.dates as mdates
plt.rcParams["font.family"] = "WenQuanYi Zen Hei"; plt.rcParams["axes.unicode_minus"] = False
OUT = Path(__file__).resolve().parents[1] / "results/compare_offset"; OUT.mkdir(parents=True, exist_ok=True)


def raw_task(args):
    """방식 1: 튀는 값 보정 없는 원본 1분 Ti, To. 실내 상수 오프셋만 (±0.3, 공기+복사), 초기 모드."""
    u, lam = args
    d = load(f"{u}호", "2022-12-21", None); n = len(d); z = np.zeros(n); qm = d.q.values
    mask = (np.arange(n) >= cf.SKIP) & ~d.ti_filled.values
    L = layers(1.0, lam); b = w.simulate(L, d.Ti.values, d.To.values); q0 = b["q_in"]
    phi = w.simulate(L, d.Ti.values + 1, d.To.values)["q_in"] - q0
    tau, V = w.modes(L, b["hi_tot"].mean(), b["ho_tot"].mean()); hrb = b["hri"].mean() / 0.9
    M = [w.simulate(L, z, z, rad="linear", hrb=hrb, T_init=V[:, j])["q_in"] for j in (0, 1)]
    X = np.column_stack([phi, M[0], M[1]]); y = qm - q0
    x = np.linalg.lstsq(X[mask], y[mask], rcond=None)[0]
    if abs(x[0]) > cd.SPEC:
        x[0] = np.sign(x[0]) * cd.SPEC; x[1:] = np.linalg.lstsq(X[mask][:, 1:], (y - X[:, 0] * x[0])[mask], rcond=None)[0]
    q = q0 + X @ x; return lam, float(np.sqrt(np.mean((q - qm)[mask] ** 2))), q, x[0]


if __name__ == "__main__":
    u = sys.argv[1] if len(sys.argv) > 1 else "607"
    with Pool(4) as p:
        R1 = p.map(raw_task, [(u, l) for l in cd.LAMS]); R = p.map(mv.responses, [(u, l) for l in cd.LAMS])
    k1 = int(np.argmin([r[1] for r in R1])); lam1, _, q1, c1 = R1[k1]
    d, mask, comp = mv.get(u); qm = d.q.values; n = len(qm); B = cd.basis(n, 60); out = {}
    for name, use_delta in [("offset", False), ("delta", True)]:
        best = None
        for _, lam, Rr, g, U in R:
            X = cd.design(Rr, g, B) if use_delta else np.column_stack([Rr[1], Rr[2], Rr[3], Rr[4]])
            x = cd.solve(X, qm - Rr[0], mask, B, mv.ALPHA) if use_delta else solve(X, qm - Rr[0], mask, [])
            q = Rr[0] + X @ x; r = np.sqrt(np.mean((q - qm)[mask] ** 2))
            if best is None or r < best[0]: best = (r, lam, q, x[:2], U)
        out[name] = best
    draw = load(f"{u}호", "2022-12-21", None)
    rm = lambda q, qq, m: (np.sqrt(np.mean((q - qq)[m] ** 2)), np.nanstd(pd.Series(np.where(m, q - qq, np.nan)).rolling(60, center=True, min_periods=30).mean()))
    m1 = (np.arange(len(draw)) >= 1440) & ~draw.ti_filled.values
    s1 = rm(q1, draw.q.values, m1); s2 = rm(out["offset"][2], qm, comp); s3 = rm(out["delta"][2], qm, comp)
    t0, t1 = pd.Timestamp("2022-12-21"), pd.Timestamp("2022-12-28")
    fig, ax = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    for a, (qq, tt, mod, ttl, col) in zip(ax, [
            (draw.q.values, draw.index, q1, f"(1) 처음 방식: 원본 1분 온도 + 실내 상수 오프셋 {c1:+.2f} K, λ {lam1:.4f} | RMSE {s1[0]:.3f}, 1시간 평균 오차 {s1[1]:.3f}", "#d62728"),
            (qm, d.index, out["offset"][2], f"(2) 튀는 값 보정 + 30분 평탄화 + 실내외 상수 오프셋 ({out['offset'][3][0]:+.2f}, {out['offset'][3][1]:+.2f} K), λ {out['offset'][1]:.4f} | RMSE {s2[0]:.3f}, 1시간 {s2[1]:.3f}", "#C4541F"),
            (qm, d.index, out["delta"][2], f"(3) (2) + 실내 시계열 보정 δ(t), λ {out['delta'][1]:.4f} | RMSE {s3[0]:.3f}, 1시간 {s3[1]:.3f}", "#2F64A8")]):
        k = (tt >= t0) & (tt < t1)
        a.plot(tt[k], qq[k], color="#999", lw=0.7, label="실측 q" + (" (원본)" if a is ax[0] else " (튀는 값 보정)"))
        a.plot(tt[k], mod[k], color=col, lw=1.1, label="모델"); a.set_title(ttl, fontsize=10); a.set_ylabel("q, W/m²")
        a.grid(alpha=.3); a.legend(frameon=False, fontsize=8.5, loc="lower right"); a.set_ylim(-13, 21)
    ax[2].xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    fig.suptitle(f"{u}호 12/21 ~ 12/28 (RMSE 는 측정 전체, 첫 24시간 제외)", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / f"fig_offset_vs_delta_{u}.png", dpi=130)
    print(u, "방식1", s1, "c", c1, "λ", lam1, "| 방식2", s2, out["offset"][3], out["offset"][1], "| 방식3", s3, out["delta"][1])
