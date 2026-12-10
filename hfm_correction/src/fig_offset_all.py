"""실내온도 오프셋을 세 호실 모두에 똑같이 넣었을 때의 검증 오차."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, final_compare as fc
OUT = fc.OUT; T = pd.read_csv(OUT / "tsi_offset.csv", dtype={"unit": str}); S0 = pd.read_csv(OUT / "summary.csv", dtype={"unit": str})
U3 = ["607", "606", "501"]; matplotlib, plt = fc._plt()
K = [("hfm", "열류계법 U 역산 (보정 없음, 기준)", fc.COL["hfm"]), ("tr", "λ + 복사온도 시간 이동", fc.COL["tr_shift"]),
     ("o24", "+ 실내온도 오프셋, 24시간 평활 (전 호실)", "#c2185b"), ("o48", "+ 실내온도 오프셋, 48시간 평활 (전 호실)", "#f2a0c0")]
fig, ax = plt.subplots(1, 2, figsize=(15, 5.2)); rows = []
for a, N in zip(ax, fc.TRAINS):
    for u in U3:
        g = lambda c: S0[(S0.unit == u) & (S0.train_days == N) & (S0.case == c)].iloc[0].test_rmse
        o = lambda w: T[(T.unit == u) & (T.train_days == N) & (T.W == w)].iloc[0].test_rmse
        rows.append(dict(unit=u, train_days=N, hfm=g("hfm"), tr=g("tr_shift"), o24=o(24), o48=o(48)))
    D = pd.DataFrame([r for r in rows if r["train_days"] == N]).set_index("unit"); x = np.arange(3)
    for k, (c, lab, col) in enumerate(K):
        a.bar(x + (k - 1.5) * .2, D[c], .19, color=col, label=lab)
        for xx, v in zip(x + (k - 1.5) * .2, D[c]): a.text(xx, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    a.set_xticks(x); a.set_xticklabels([f"{u}호" for u in U3]); a.set_ylabel("검증 RMSE, W/m²"); a.grid(axis="y", alpha=.25)
    a.set_title(f"학습 {N}일", loc="left", fontsize=11); a.legend(frameon=False, fontsize=8.5)
    for s in ("top", "right"): a.spines[s].set_visible(False)
fig.suptitle("실내온도 오프셋을 세 호실 모두 같은 방식으로 넣으면 (낮을수록 좋음)", fontsize=12)
fig.tight_layout(); fig.savefig(OUT / "fig_offset_all_rooms.png", dpi=140)
pd.DataFrame(rows).to_csv(OUT / "offset_all_rooms.csv", index=False); print(pd.DataFrame(rows).round(3).to_string(index=False))
