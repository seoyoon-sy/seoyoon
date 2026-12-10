"""501호 학습 7일이 왜 나빠지는가: 촘촘한 격자로도 안 되는 이유 (앞쪽 12/24~27 과대예측이 λ 를 끌어내림)."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, final_compare as fc, explore_params as ep
OUT = fc.OUT; F = pd.read_csv(OUT / "fine_501.csv"); F = F[F.case == "tr_shift"]
S0 = pd.read_csv(OUT / "summary.csv", dtype={"unit": str}); fc.prep(); matplotlib, plt = fc._plt()
fig, ax = plt.subplots(1, 3, figsize=(18, 5), gridspec_kw=dict(width_ratios=[1, 1, 1.5]))
C = {3: "#257de0", 7: "#c2185b"}
for N in (3, 7):
    f = F[F.train_days == N].sort_values("tr_shift"); h = S0[(S0.unit == "501") & (S0.train_days == N) & (S0.case == "hfm")].iloc[0]
    ax[0].plot(f.tr_shift, f.test_rmse, "o-", ms=3, c=C[N], label=f"학습 {N}일: 시간 이동값마다 검증 오차 (λ 는 학습으로 맞춤)")
    ax[0].axhline(h.test_rmse, c=C[N], ls=":", lw=1.2, label=f"학습 {N}일 보정 없는 기준 {h.test_rmse:.2f}")
    ax[1].plot(f.tr_shift, f.lam, "o-", ms=3, c=C[N], label=f"학습 {N}일")
ax[0].set_xlabel("복사온도 시간 이동 (분, 5분 간격)"); ax[0].set_ylabel("검증 RMSE, W/m²"); ax[0].legend(frameon=False, fontsize=7.5)
ax[0].set_title("① 5분 간격으로 촘촘히 훑어도 학습 7일은\n어떤 값도 기준선(점선) 아래로 못 내려감", loc="left", fontsize=10)
ax[1].set_xlabel("복사온도 시간 이동 (분)"); ax[1].set_ylabel("학습으로 맞춘 λ, W/mK"); ax[1].legend(frameon=False, fontsize=8)
ax[1].set_title("② 차이는 λ: 학습 7일이 λ 를 약 3% 낮게 잡음", loc="left", fontsize=10)
d = ep.mv.get("501", True)[0]
for k, N in enumerate((3, 7)):
    P = pd.read_csv(OUT / f"pred_501_train{N}.csv", index_col=0, parse_dates=True)
    r = (P.tr_shift - P.meas).resample("1D").mean()
    ax[2].bar(np.arange(len(r)) + (k - .5) * .38, r.values, .36, color=C[N], label=f"학습 {N}일 (마지막 학습일 {r.index[N-1]:%m/%d})")
ax[2].set_xticks(np.arange(len(r))); ax[2].set_xticklabels([f"{t:%m/%d}" for t in r.index], rotation=60, fontsize=8)
ax[2].axhline(0, c="k", lw=.7); ax[2].axvspan(6.5, len(r) - .5, color="#f47230", alpha=.07, lw=0)
ax[2].axvspan(2.5, 6.5, color="#9aa0a6", alpha=.12, lw=0); ax[2].text(4.5, -.45, "12/24~27\n모델 과대예측\n(7일 학습에만 포함)", ha="center", fontsize=8.5)
ax[2].text(len(r) - 3.5, .5, "검증 기간", ha="center", fontsize=9, color="#b4501b")
ax[2].set_ylabel("일평균 잔차 (모델 - 실측), W/m²"); ax[2].legend(frameon=False, fontsize=8, loc="lower left")
ax[2].set_title("③ 일평균 잔차: 7일 학습은 앞쪽 과대예측까지 맞추려고\nλ 를 낮춤 → 검증 기간 과소예측이 커짐", loc="left", fontsize=10)
for a in ax:
    a.grid(alpha=.25)
    for s in ("top", "right"): a.spines[s].set_visible(False)
fig.suptitle("501호, λ + 복사온도 시간 이동: 학습 3일은 괜찮고 7일은 나빠지는 이유", fontsize=12)
fig.tight_layout(); fig.savefig(OUT / "fig_501_7d_why.png", dpi=140)
