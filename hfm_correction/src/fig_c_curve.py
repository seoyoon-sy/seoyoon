import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, final_compare as fc
OUT = fc.OUT; matplotlib, plt = fc._plt(); T = pd.read_csv(OUT / "tro_damp_fine2.csv", dtype={"unit": str})
fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
for a, u in zip(ax, ["607", "606", "501"]):
    g = T[T.unit == u].sort_values("c"); ct = g.loc[g.train.idxmin()]; cv = g.loc[g.after3.idxmin()]
    a.plot(g.c, g.train, "o-", ms=3, c="#257de0", label="학습 3일 (이 값으로 c 선택)")
    a.plot(g.c, g.after3, "o-", ms=3, c="#c2185b", label="4일째~ 전체 (검증)")
    a.plot(g.c, g.d24_27, "--", c="#9aa0a6", lw=1, label="12/24~27")
    a.plot(g.c, g.d28, ":", c="#555555", lw=1.2, label="12/28~")
    a.axvline(ct.c, c="#257de0", lw=1, alpha=.6); a.axvline(cv.c, c="#c2185b", lw=1, alpha=.6, ls="--")
    a.text(.98, .97, f"학습이 고르는 c = {ct.c:.2f} → 검증 {ct.after3:.3f}\n검증 최소 c = {cv.c:.2f} → 검증 {cv.after3:.3f} (참고)\nc = 0 → 검증 {g.after3.iloc[0]:.3f}",
           transform=a.transAxes, ha="right", va="top", fontsize=9, bbox=dict(fc="white", ec="#cccccc"))
    a.set_title(f"{u}호", loc="left", fontsize=11); a.set_xlabel("복도 복사온도 완화 c"); a.set_ylabel("RMSE, W/m²"); a.grid(alpha=.25)
    for s in ("top", "right"): a.spines[s].set_visible(False)
ax[0].legend(frameon=False, fontsize=8.5, loc="center left")
fig.suptitle("복도 복사온도 완화 c 를 0.02 간격으로 (λ + 복사온도 이동 기반, 학습 3일): 파란 세로선 = 학습이 고르는 값, 빨간 점선 = 검증으로 봤을 때 최선 (참고용)", fontsize=11.5)
fig.tight_layout(); fig.savefig(OUT / "fig_c_curve.png", dpi=140)
