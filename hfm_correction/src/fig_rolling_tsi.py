"""롤링 검증: 실내 대류계수 1.7 (원래) vs 2.5 (표준 수평 열류) — 창 밖 열류 오차, 창 밖 표면온도 오차, U."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, final_compare as fc
OUT = fc.OUT; matplotlib, plt = fc._plt(); fc.prep()
A = pd.read_csv(OUT / "rolling_hci1.7.csv", dtype={"unit": str}); B = pd.read_csv(OUT / "rolling_hci2.5.csv", dtype={"unit": str})
UN = ["607", "606", "501"]; t0 = pd.Timestamp("2022-12-21")
# (표, 경우, 이름, 색, 선)
CS = [(A, "hfm", "보정 없음 (U 역산)", fc.COL["hfm"], "-"),
      (A, "tr_shift", "λ + 복사온도 이동, 실내 대류 1.7", fc.COL["tr_shift"], "-"),
      (B, "tr_shift", "λ + 복사온도 이동, 실내 대류 2.5", "#6a4ce2", "-"),
      (A, "damp", "(501호) + 복도 완화, 실내 대류 1.7", fc.COL["tr_shift"], "--"),
      (B, "damp", "(501호) + 복도 완화, 실내 대류 2.5", "#6a4ce2", "--")]
ROWS = [("outside", "창 밖 열류 오차 (RMSE, W/m²)"), ("tsi_outside", "창 밖 표면온도 오차 (RMSE, K)"), ("U", "그 창에서 얻은 U (W/m²K)")]
for N in [3, 7]:
    fig, ax = plt.subplots(3, 3, figsize=(20, 13), sharex="col")
    for j, u in enumerate(UN):
        for i, (col, lab) in enumerate(ROWS):
            a = ax[i, j]
            for T, k, nm, c, ls in CS:
                h = T[(T.unit == u) & (T.N == N) & (T.case == k)].sort_values("s")
                if h.empty: continue
                x = [t0 + pd.Timedelta(days=int(s)) for s in h.s]
                txt = f"{h[col].mean():.3f} ± {h[col].std():.3f}" if col == "U" else f"평균 {h[col].mean():.3f}"
                a.plot(x, h[col], ls, marker="o", c=c, ms=4, lw=1.6, label=f"{nm}  {txt}")
            if col == "tsi_outside":
                a.axhspan(0, 0.15, color="#888888", alpha=.12, lw=0)
                a.text(.99, .03, "회색 = 센서 정확도 정도 (±0.1~0.2 K)", transform=a.transAxes, ha="right", fontsize=8, color="#555555")
                a.set_ylim(bottom=0)
            a.set_title(f"{u}호 · {lab}", loc="left", fontsize=10.5); a.legend(frameon=False, fontsize=7.6); a.grid(alpha=.25)
            a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d"))
            if i == 2: a.set_xlabel("학습 창 시작일")
            for s in ("top", "right"): a.spines[s].set_visible(False)
    fig.suptitle(f"학습 {N}일 롤링 (창을 하루씩 밀며 매번 다시 맞춤): 실내 대류계수 1.7 → 2.5 로 바꾸면 표면온도 오차는 절반, 열류 오차와 U 는 거의 그대로", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 1 - 0.5 / fig.get_figheight()]); fig.savefig(OUT / f"fig_rolling_tsi_{N}d.png", dpi=110)
print("ok")
