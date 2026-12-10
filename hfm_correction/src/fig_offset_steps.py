"""501호 실내온도 오프셋이 만들어지는 과정을 단계별 그림으로 (학습 3일)."""
import sys; sys.path.insert(0, "src")
import pickle, numpy as np, pandas as pd
import explore_params as ep, final_compare as fc, tsi_offset as to
u, wi, N = "501", 0, 3
fc.prep(); matplotlib, plt = fc._plt()
p, off = to.offset(u, wi, 0); s = to.S0[(to.S0.unit == u) & (to.S0.train_days == N) & (to.S0.case == "tr_shift")].iloc[0]
_, _, U = ep.sim(u, p, float(s.lam)); Tm = ep.LAST["Tsi"].copy(); k = 1 / (1 - U / ep.LAST["hi_tot"].mean())
Tsi = ep.tsi(u); d = Tsi - Tm; g = to.lp(d, 24); tr = ep.data(u)[3][wi]; gm = np.nanmean(g[tr])
off_final = pickle.load(open(fc.OUT / "tsi_offset.pkl", "rb"))[(u, wi, 24)][1]
Ti = ep.data(u)[0]; t = ep.mv.get(u, True)[0].index; m = np.arange(len(t)) >= 180
fig, ax = plt.subplots(4, 1, figsize=(13, 13), sharex=True)
def deco(a, title):
    a.set_title(title, loc="left", fontsize=11); a.grid(alpha=.25)
    a.axvspan(t[0], t[0] + pd.Timedelta(days=N), color="#257de0", alpha=.08, lw=0)
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
a = ax[0]; a.plot(t[m], Tsi[m], c="#191919", lw=1.3, label="실측 벽 표면온도 (열류계 옆 센서)")
a.plot(t[m], Tm[m], c="#f47230", lw=1.1, label="모델 벽 표면온도 (실내 공기온도·복도 온도로 계산, λ 0.096, 복사온도 -45분)")
a.set_ylabel("°C"); a.legend(frameon=False, fontsize=9, loc="lower right")
deco(a, "① 실측 표면온도와 모델 표면온도를 나란히 놓는다 (열류는 쓰지 않음)")
a = ax[1]; a.plot(t[m], d[m], c="#9aa0a6", lw=.7, label="차이 (실측 - 모델), 1분 값")
a.plot(t[m], g[m], c="#1a9e5a", lw=2, label="24시간 이동평균"); a.axhline(gm, c="#257de0", ls="--", lw=1.3, label=f"학습 기간 평균 {gm:+.2f} K")
a.axhline(0, c="k", lw=.6); a.set_ylabel("K"); a.legend(frameon=False, fontsize=9, loc="upper left")
a.set_ylim(-.15, .65); a.text(t[7500], -.1, "12/26 표면온도 순간 튐(-0.9 K)은 축 밖, 24시간 평균에는 영향 작음", fontsize=8, color="#666")
deco(a, "② 차이를 구하고 24시간 평균으로 하루 주기 흔들림을 없앤다")
a = ax[2]; a.plot(t[m], (k * (g - gm))[m], c="#1a9e5a", lw=1.2, ls="--", label=f"1회 계산: {k:.2f} × (24시간 평균 - 학습 평균)")
a.plot(t[m], off_final[m], c="#c2185b", lw=2, label="최종 오프셋 (3번 반복: 오프셋을 넣으면 모델 표면온도도 바뀌므로)")
a.axhline(0, c="k", lw=.6); a.set_ylabel("K"); a.legend(frameon=False, fontsize=9, loc="upper left")
a.annotate(f"마지막 날 약 +{np.mean(off_final[-1440:]):.2f} K", (t[-700], off_final[-700]), (t[-4500], off_final[-700] + .12),
           arrowprops=dict(arrowstyle="->", color="#c2185b"), color="#c2185b", fontsize=10)
deco(a, f"③ 표면온도 차이를 실내온도 차이로 바꾼다: × {k:.2f} = 1/(1 - U/h_i), 정상상태 식에서 나온 값 (맞춘 값 아님)")
a = ax[3]; a.plot(t[m], Ti[m], c="#191919", lw=1.1, label="측정 실내 공기온도")
a.plot(t[m], (Ti + off_final)[m], c="#c2185b", lw=1.1, label="모델에 넣은 실내온도 = 측정값 + 오프셋 (복사온도에도 같이 들어감)")
a.set_ylabel("°C"); a.legend(frameon=False, fontsize=9, loc="lower right")
deco(a, "④ 공기온도에 더해 모델에 넣는다 → 그 다음 학습 기간 열류로 λ 만 다시 맞춘다")
ax[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d"))
fig.suptitle("501호 실내온도 오프셋 만드는 과정 (학습 3일, 파란 바탕 = 학습 기간, 공백 구간은 Ti 채운 값)", fontsize=13)
fig.tight_layout(); fig.savefig(fc.OUT / "fig_offset_steps_501.png", dpi=140)
