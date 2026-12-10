"""bc_sweep_fine 곡선: 호실(행) x 인자(열), 학습 N일 (argv). 학습이 고르는 값(파랑), 검증 최소(빨강 점선, 참고), 기본값(회색)."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, final_compare as fc
OUT = fc.OUT; matplotlib, plt = fc._plt(); N = int(sys.argv[1]) if len(sys.argv) > 1 else 3
T = pd.read_csv(OUT / "bc_sweep_fine.csv", dtype={"unit": str}); T = T[T.train_days == N].drop_duplicates(["unit", "var", "value"])
VARS = [("ti_off", "실내온도 오프셋 (공기+복사, K)", 0.0), ("tr_off", "실내 복사온도만 오프셋 (K)", 0.0), ("hci", "실내 대류계수 (W/m²K)", 1.7),
        ("to_off", "복도온도 오프셋 (K)", 0.0), ("hco", "복도 대류계수 (W/m²K)", 4.2), ("c", "복도 복사온도 완화 c", 0.0)]
VL = "4일째~ 전체" if N == 3 else "12/28~ (8일째~)"
fig, ax = plt.subplots(3, 6, figsize=(29, 13), sharey="row"); rows = []
for i, u in enumerate(["607", "606", "501"]):
    for j, (k, lab, d0) in enumerate(VARS):
        a = ax[i, j]; g = T[(T.unit == u) & (T["var"] == k)].sort_values("value")
        if g.empty: a.set_visible(False); continue
        bt = g.loc[g.train.idxmin()]; bv = g.loc[g.after.idxmin()]; b0 = g.iloc[(g.value - d0).abs().argmin()]
        a.plot(g.value, g.train, "-", c="#257de0", lw=1.6, label=f"학습 {N}일 (이걸로 선택)")
        a.plot(g.value, g.after, "-", c="#c2185b", lw=1.6, label=f"{VL} (검증)")
        if N == 3:
            a.plot(g.value, g.d24_27, "--", c="#9aa0a6", lw=1, label="12/24~27"); a.plot(g.value, g.d28, ":", c="#555555", lw=1.2, label="12/28~")
        a.axvline(bt.value, c="#257de0", lw=1.2, alpha=.7); a.axvline(bv.value, c="#c2185b", lw=1, ls="--", alpha=.7); a.axvline(d0, c="#999999", lw=.8, ls=(0, (1, 2)))
        edge = " (범위 끝!)" if bt.value in (g.value.min(), g.value.max()) else ""
        dv = (bt.after / b0.after - 1) * 100; col = "#c2185b" if dv > 0.5 else ("#1a9e5a" if dv < -0.5 else "#444444")
        a.text(.98, .97, f"기본 {d0:g}: 검증 {b0.after:.3f}, U {b0.U:.3f}\n학습 선택 {bt.value:g}{edge}\n → 검증 {bt.after:.3f} ({dv:+.0f}%), U {bt.U:.3f}\n검증 최소 {bv.value:g} → {bv.after:.3f} (참고)",
               transform=a.transAxes, ha="right", va="top", fontsize=8.3, color=col, bbox=dict(fc="white", ec=col, alpha=.9))
        a.set_title(f"{u}호 · {lab}", loc="left", fontsize=10); a.grid(alpha=.25)
        if j == 0: a.set_ylabel("RMSE, W/m²")
        if i == 2: a.set_xlabel(lab)
        for s in ("top", "right"): a.spines[s].set_visible(False)
        rows.append(dict(학습일=N, 호실=u, 인자=lab, 기본_검증=round(b0.after, 3), 기본_학습=round(b0.train, 3), 기본_U=round(b0.U, 3), 학습선택=bt.value, 범위끝=bool(edge),
                         선택_학습=round(bt.train, 3), 선택_검증=round(bt.after, 3), 변화율=round(dv, 1), 선택_U=round(bt.U, 3), U변화율=round((bt.U / b0.U - 1) * 100, 1), 검증최소값=bv.value, 검증최소=round(bv.after, 3)))
    if (T.unit == u).any(): lo = T[T.unit == u][["train", "after"]].min().min(); ax[i, 0].set_ylim(lo * .93, min(T[T.unit == u][["train", "after"]].max().max(), lo * 1.9))
ax[0, 0].legend(frameon=False, fontsize=8.5, loc="lower left")
fig.suptitle(f"학습 {N}일: λ + 복사온도 이동 위에 인자 하나씩 촘촘히 (값마다 λ 직접 최적화) — 파랑 세로선: 학습이 고르는 값, 빨강 점선: 검증 최소(참고), 회색 점선: 기본값", fontsize=13)
fig.tight_layout(); fig.savefig(OUT / f"fig_bc_fine_{N}d.png", dpi=110)
S = pd.DataFrame(rows); S.to_csv(OUT / f"bc_fine_summary_{N}d.csv", index=False, encoding="utf-8-sig"); pd.set_option("display.width", 300); print(S.to_string(index=False))
