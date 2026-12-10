"""롤링 검증 그림 — 호실별 동시 맞춤 값을 고정하고 창을 하루씩 밀며 λ 만 다시 맞춘 결과를 기존 방법과 비교.
행: 창 밖 열류 오차, 창 밖 표면온도 오차, U. 열: 호실. 학습 3일·7일 각각 (있는 것만)."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, final_compare as fc
OUT = fc.OUT; matplotlib, plt = fc._plt(); fc.prep(); UN = ["607", "606", "501"]; t0 = pd.Timestamp("2022-12-21")
rd = lambda f: pd.read_csv(OUT / f, dtype={"unit": str}) if (OUT / f).exists() else None
A = rd("rolling_hci1.7.csv")
JS = pd.concat([x for x in [rd("rolling_joint_strict_3d.csv"), rd("rolling_joint_strict.csv")] if x is not None])
JT = pd.concat([x for x in [rd("rolling_joint_3d.csv"), rd("rolling_joint.csv"), rd("rolling_joint_3d_7d.csv")] if x is not None] or [pd.DataFrame(columns=A.columns)])
CS = [(A, "hfm", "보정 없음 (U 역산)", fc.COL["hfm"], "-"),
      (A, "tr_shift", "λ + 복사온도 이동 (hci 1.7)", fc.COL["tr_shift"], "-"),
      (A, "damp", "(501호) + 복도 완화 (hci 1.7)", fc.COL["tr_shift"], "--"),
      (JS, "joint", "동시 맞춤 — 표면온도 엄격", "#6a4ce2", "-"),
      (JT, "joint", "동시 맞춤 — 표면온도 0.1 K 허용", "#257de0", "-")]
ROWS = [("outside", "창 밖 열류 오차 (RMSE, W/m²)"), ("tsi_outside", "창 밖 표면온도 오차 (RMSE, K)"), ("U", "그 창에서 얻은 U (W/m²K)")]
for N in [3, 7]:
    if not any(((T.N == N) & (T.case == "joint")).any() for T in (JS, JT) if len(T)): continue
    fig, ax = plt.subplots(3, 3, figsize=(20, 13), sharex="col")
    for j, u in enumerate(UN):
        for i, (col, lab) in enumerate(ROWS):
            a = ax[i, j]
            for T, k, nm, c, ls in CS:
                if not len(T): continue
                h = T[(T.unit == u) & (T.N == N) & (T.case == k)].sort_values("s")
                if h.empty: continue
                x = [t0 + pd.Timedelta(days=int(s)) for s in h.s]
                txt = f"{h[col].mean():.3f} ± {h[col].std():.3f}" if col == "U" else f"평균 {h[col].mean():.3f}"
                a.plot(x, h[col].astype(float), ls, marker="o", c=c, ms=4, lw=1.6, label=f"{nm}  {txt}")
            if col == "tsi_outside":
                a.axhspan(0, 0.15, color="#888888", alpha=.12, lw=0); a.set_ylim(bottom=0)
                a.text(.99, .97, "회색 = 센서 정확도 정도", transform=a.transAxes, ha="right", va="top", fontsize=8, color="#555555")
            a.set_title(f"{u}호 · {lab}", loc="left", fontsize=10.5); a.legend(frameon=False, fontsize=7.6); a.grid(alpha=.25)
            a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d"))
            if i == 2: a.set_xlabel("학습 창 시작일")
            for s in ("top", "right"): a.spines[s].set_visible(False)
    fig.suptitle(f"학습 {N}일 롤링: 첫 창에서 고른 호실별 경계조건을 고정하고 창을 하루씩 밀며 λ 만 다시 맞춤 — 열류(위)·표면온도(가운데)·U(아래)", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 1 - 0.5 / fig.get_figheight()]); fig.savefig(OUT / f"fig_rolling_joint_{N}d.png", dpi=110)
print("ok")
