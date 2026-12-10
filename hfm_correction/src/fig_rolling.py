"""롤링 검증 그림: ① 창 밖 오차와 U (창 시작일별), ② 열류 (창마다 예측한 열류의 범위), ③ 날짜별 오차 열지도."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, explore_params as ep, final_compare as fc
OUT = fc.OUT; matplotlib, plt = fc._plt(); fc.prep()
R = pd.read_csv(OUT / "rolling.csv", dtype={"unit": str}); Dl = pd.read_csv(OUT / "rolling_daily.csv", dtype={"unit": str}); Q = np.load(OUT / "rolling_q30.npz")
CS = [("hfm", "보정 없음 (U 역산)", fc.COL["hfm"]), ("lam", "λ 만", "#257de0"), ("tr_shift", "λ + 복사온도 이동 (호실 값 고정)", fc.COL["tr_shift"]),
      ("tr_resel", "λ + 복사온도 이동 (창마다 다시 고름)", "#6a4ce2"), ("damp", "λ + 복사온도 이동 + 복도 완화 0.14", "#c2185b")]
UN = ["607", "606", "501"]; t0 = pd.Timestamp("2022-12-21")
# ① 오차 · U
fig, ax = plt.subplots(4, 3, figsize=(20, 15))
for j, u in enumerate(UN):
    for i, N in enumerate([3, 7]):
        g = R[(R.unit == u) & (R.N == N)]; a, b = ax[2 * i, j], ax[2 * i + 1, j]
        for k, nm, col in CS:
            h = g[g.case == k].sort_values("s")
            if h.empty: continue
            x = [t0 + pd.Timedelta(days=int(s)) for s in h.s]
            a.plot(x, h.outside, "o-", c=col, ms=4, lw=1.4, label=f"{nm}  평균 {h.outside.mean():.3f}")
            b.plot(x, h.U, "o-", c=col, ms=4, lw=1.4, label=f"{nm}  U {h.U.mean():.3f} ± {h.U.std():.3f}")
        a.set_title(f"{u}호 · 학습 {N}일: 창 밖 열류 오차 (RMSE, 2일째~)", loc="left", fontsize=10.5); a.set_ylabel("RMSE, W/m²")
        b.set_title(f"{u}호 · 학습 {N}일: 창마다 얻은 U", loc="left", fontsize=10.5); b.set_ylabel("U, W/m²K")
        a.legend(frameon=False, fontsize=7.8); b.legend(frameon=False, fontsize=7.8)
        for c in (a, b):
            c.grid(alpha=.25); c.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d")); c.set_xlabel("학습 창 시작일")
            for s in ("top", "right"): c.spines[s].set_visible(False)
fig.suptitle("롤링 검증: 학습 창을 하루씩 밀면서 매번 처음부터 다시 맞춤 — 위: 창 밖 날짜의 열류 오차, 아래: 그때 얻은 U (흔들림이 작을수록 방법이 안정)", fontsize=12.5)
fig.tight_layout(); fig.savefig(OUT / "fig_rolling_summary.png", dpi=110)
# ② 열류: 창마다 예측한 열류의 범위 (최소~최대)
for N in [3, 7]:
    fig, ax = plt.subplots(3, 1, figsize=(16, 13))
    for a, u in zip(ax, UN):
        d = ep.mv.get(u, True)[0]; qm, m = ep.data(u)[2], ep.data(u)[5]
        idx = d.index[::30][:len(Q[f"{u}_{N}_0_hfm"])]
        qm30 = pd.Series(np.where(m, qm, np.nan)).groupby(np.arange(len(qm)) // 30).mean().values[:len(idx)]
        a.plot(idx, qm30, c="#191919", lw=1.8, label="실측", zorder=5)
        for k, nm, col in CS:
            ks = sorted([x for x in Q.files if x.startswith(f"{u}_{N}_") and x.endswith(f"_{k}")])
            if not ks or k in ("lam", "tr_resel"): continue
            A = np.array([Q[x][:len(idx)] for x in ks]); A[:, :2 * 48] = np.nan; g = R[(R.unit == u) & (R.N == N) & (R.case == k)]
            a.fill_between(idx, np.nanmin(A, 0), np.nanmax(A, 0), color=col, alpha=.25, lw=0, label=f"{nm}: 창 {len(ks)}개 예측 범위 (창 밖 평균 {g.outside.mean():.3f})")
        a.set_title(f"{u}호 · 학습 {N}일 창을 하루씩 밀며 맞춘 열류 (띠 = 창마다 다른 예측의 최소~최대, 좁고 실측을 지날수록 좋음; 시작 2일은 초기 상태 영향이라 뺌)", loc="left", fontsize=10.5)
        lo, hi = np.nanmin(qm30[96:]), np.nanmax(qm30[96:]); a.set_ylim(lo - 1.2, hi + 1.2); a.set_xlim(idx[96], idx[-1])
        a.set_ylabel("열류, W/m²"); a.legend(frameon=False, fontsize=8.5, loc="lower left"); a.grid(alpha=.25)
        a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d"))
        for s in ("top", "right"): a.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / f"fig_rolling_flux_{N}d.png", dpi=115)
# ③ 날짜별 오차 열지도 (보정 없음 vs λ + 복사온도 이동 vs + 복도 완화(501호))
for N in [3, 7]:
    fig, ax = plt.subplots(3, 3, figsize=(24, 13))
    for i, u in enumerate(UN):
        for j, (k, nm) in enumerate([("hfm", "보정 없음 (U 역산)"), ("tr_shift", "λ + 복사온도 이동"), ("damp", "λ + 복사온도 이동 + 복도 완화 0.14")]):
            a = ax[i, j]; g = Dl[(Dl.unit == u) & (Dl.N == N) & (Dl.case == k)].pivot(index="s", columns="day", values="rmse")
            if g.empty: a.axis("off"); a.text(.5, .5, "501호만 해당", ha="center", va="center", color="#888888", transform=a.transAxes); continue
            V = g.values.copy()
            for r, s0 in enumerate(g.index):
                for c, dd in enumerate(g.columns):
                    if dd < 2 and not (s0 <= dd < s0 + N): V[r, c] = np.nan      # 시작 2일은 초기 상태 영향이라 검증에서 뺌
            im = a.imshow(V, aspect="auto", cmap="Blues", vmin=0, vmax=1.0)
            for r, s0 in enumerate(g.index): a.add_patch(matplotlib.patches.Rectangle((list(g.columns).index(s0) - .5, r - .5), N, 1, fill=False, ec="#c2185b", lw=1.5))
            for r in range(V.shape[0]):
                for c in range(V.shape[1]):
                    if np.isfinite(V[r, c]): a.text(c, r, f"{V[r, c]:.2f}", ha="center", va="center", fontsize=7, color="white" if V[r, c] > .6 else "#222222")
            vv = np.nanmean([V[r, c] for r, s0 in enumerate(g.index) for c, dd in enumerate(g.columns) if dd >= 2 and not (s0 <= dd < s0 + N)])
            a.set_xticks(range(V.shape[1])); a.set_xticklabels([f"{(t0 + pd.Timedelta(days=int(c))):%m/%d}" for c in g.columns], fontsize=8)
            a.set_yticks(range(V.shape[0])); a.set_yticklabels([f"{(t0 + pd.Timedelta(days=int(s))):%m/%d}~" for s in g.index], fontsize=8)
            a.set_title(f"{u}호 · {nm}  (검증 칸 평균 {vv:.2f})", loc="left", fontsize=10.5); a.set_ylabel("학습 창 시작")
    fig.colorbar(im, ax=ax, shrink=.5, label="그날 열류 RMSE, W/m²")
    fig.suptitle(f"학습 {N}일 롤링: 날짜별 열류 오차 (행 = 학습 창, 빨간 테두리 = 학습한 날, 나머지 = 검증한 날, 빈칸 = 시작 2일 초기 상태 구간)", fontsize=12.5)
    fig.savefig(OUT / f"fig_rolling_heat_{N}d.png", dpi=105, bbox_inches="tight")
print("ok")
