"""표면온도 그림: ① 실측 Tsi vs 모델 (기준 hci 1.7, hci 2.5, 실내온도 오프셋), ② hci 에 따른 열류·표면온도 오차."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, explore_params as ep, final_compare as fc, bc_sweep_fine as bf, tsi_check as tc
OUT = fc.OUT; matplotlib, plt = fc._plt(); fc.prep(); C = pd.read_csv(OUT / "tsi_check.csv", dtype={"unit": str}); H = pd.read_csv(OUT / "tsi_hci.csv", dtype={"unit": str})
Q = np.load(OUT / "tsi_check_q30.npz"); UN = ["607", "606", "501"]; N = 3
fig, ax = plt.subplots(3, 2, figsize=(19, 13), gridspec_kw=dict(width_ratios=[2.4, 1]))
for i, u in enumerate(UN):
    d = ep.mv.get(u, True)[0]; idx = d.index[::30][:len(Q[f"{u}_meas"])]; a = ax[i, 0]
    h = H[(H.unit == u) & (H.N == N) & np.isclose(H.hci, 2.5)].iloc[0]; q, T, U = tc.sim_tsi(u, {**bf.base(u, N), "hci": 2.5}, float(h.lam), 0)
    m = ep.data(u)[5]; T30 = pd.Series(np.where(m, T, np.nan)).groupby(np.arange(len(T)) // 30).mean().values
    S = [("실측 표면온도", Q[f"{u}_meas"], "#191919", 1.8), ("λ + 복사온도 이동 (hci 1.7)", Q[f"{u}_{N}_tr_shift"], fc.COL["tr_shift"], 1.2),
         ("λ + 복사온도 이동, hci 2.5 (ISO 6946 값)", T30, "#257de0", 1.2), (C[(C.unit == u) & (C.N == N) & (C.case == "ti_off")].name.iloc[0].strip(), Q[f"{u}_{N}_ti_off"], "#9aa0a6", 1.0)]
    for nm, y, col, lw in S: a.plot(idx, y[:len(idx)], c=col, lw=lw, label=nm)
    a.axvspan(d.index[0], d.index[0] + pd.Timedelta(days=N), color="#257de0", alpha=.08, lw=0)
    a.set_title(f"{u}호 실내 표면온도 (학습 3일, 30분 평균)", loc="left", fontsize=11); a.set_ylabel("표면온도, °C"); a.legend(frameon=False, fontsize=8.5, loc="lower left")
    a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d")); a.grid(alpha=.25)
    b = ax[i, 1]; dd = None; m30 = Q[f"{u}_meas"][:len(idx)]
    for j, (nm, y, col, lw) in enumerate(S[1:]):
        r = pd.Series(y[:len(idx)] - m30, index=idx).resample("1D").mean(); dd = r.index
        b.bar(np.arange(len(r)) + (j - 1) * .27, r.values, .25, color=col, label=nm.split(" (")[0] if j < 2 else nm)
    b.set_xticks(np.arange(len(dd))); b.set_xticklabels([f"{t:%d}" for t in dd]); b.axhline(0, c="k", lw=.7); b.set_ylabel("일평균 표면온도 차 (모델-실측), K")
    b.axvspan(-.5, N - .5, color="#257de0", alpha=.08, lw=0); b.grid(alpha=.25); b.set_ylim(-2.1, 1.0)
    if i == 0: b.legend(frameon=False, fontsize=7.5, loc="lower right")
    for c in (a, b):
        for s in ("top", "right"): c.spines[s].set_visible(False)
fig.suptitle("열류로 맞춘 모델이 실내 표면온도도 맞추는가 — 기준(hci 1.7)은 0.25~0.3 K 낮고, 실내온도 오프셋은 1.5~1.8 K 어긋남, hci 2.5 면 거의 맞음", fontsize=12.5)
fig.tight_layout(rect=[0, 0, 1, .97]); fig.savefig(OUT / "fig_tsi_series.png", dpi=115)
# ② hci 곡선
fig, ax = plt.subplots(2, 3, figsize=(19, 9.5))
for j, u in enumerate(UN):
    for N_, ls in [(3, "-"), (7, "--")]:
        h = H[(H.unit == u) & (H.N == N_)].sort_values("hci")
        ax[0, j].plot(h.hci, h.q_train, ls, c="#257de0", lw=1.5, label=f"열류 학습 {N_}일"); ax[0, j].plot(h.hci, h.q_after, ls, c="#c2185b", lw=1.5, label=f"열류 검증 (학습 {N_}일)")
        ax[1, j].plot(h.hci, h.tsi_train, ls, c="#257de0", lw=1.5, label=f"표면온도 학습 {N_}일"); ax[1, j].plot(h.hci, h.tsi_after, ls, c="#c2185b", lw=1.5, label=f"표면온도 검증 (학습 {N_}일)")
    for a in ax[:, j]:
        a.axvline(1.7, c="#999999", lw=.8, ls=":"); a.axvline(2.5, c="#1a9e5a", lw=1, ls="--"); a.grid(alpha=.25)
        for s in ("top", "right"): a.spines[s].set_visible(False)
    ax[0, j].set_title(f"{u}호 · 열류 RMSE (W/m²)", loc="left"); ax[1, j].set_title(f"{u}호 · 표면온도 RMSE (K)", loc="left"); ax[1, j].set_xlabel("실내 대류계수 hci, W/m²K (회색 1.7 = 지금, 초록 2.5 = ISO 6946)")
    ax[0, j].legend(frameon=False, fontsize=8); ax[1, j].legend(frameon=False, fontsize=8)
fig.suptitle("실내 대류계수에 따른 열류 오차(위)와 표면온도 오차(아래) — 값마다 λ 는 열류로 다시 맞춤 (실선 학습 3일, 점선 7일)", fontsize=12.5)
fig.tight_layout(rect=[0, 0, 1, .96]); fig.savefig(OUT / "fig_tsi_hci.png", dpi=115); print("ok")
