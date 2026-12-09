"""501호 촘촘한 격자: 복사온도 시간 이동 5분 간격, 안쪽 층 열용량 배수 0.025 간격, 두 변수 조합 (5분 × 0.05).
틀은 final_compare 와 같음 (학습 첫 3일·7일, 검증 8일째부터, 값마다 λ 격자 15개 + 포물선, 초기 모드 2개 학습 기간에서 맞춤).
값 고르기는 학습 오차로만. 검증 오차는 보고용.
결과: results/final/fine_501.csv, fine_501_best.csv, fig_fine_501.png, fig_flux_501_fine.png
실행: python src/fine_501.py"""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import make_voltra_delta as mv
import explore_params as ep
import final_compare as fc
from calibrate_cap import parabola

U_ = "501"
TR = np.arange(-120, 1, 5.); CAP = np.round(np.arange(0.70, 1.301, 0.025), 3)
TR2 = np.arange(-90, 1, 5.); CAP2 = np.round(np.arange(0.80, 1.201, 0.05), 3)
SPECS = [("tr_shift", {"tr_shift": v}) for v in TR] + [("cap_in", {"cap_in": v}) for v in CAP] + \
        [("tr_cap", {"tr_shift": a, "cap_in": b}) for a in TR2 for b in CAP2]


def ev(a):
    """한 경우: 학습 3일·7일 각각 λ 포물선 → 예측 → 점수."""
    nm, kv = a; p = {**ep.DEF, **kv}; out = []
    S = np.array([fc.task((U_, p, l))[0] for l in fc.LAMS])
    for wi, N in enumerate(fc.TRAINS):
        lam, _, edge = parabola(fc.LAMS, S[:, wi]); q, U = fc.predict(U_, p, lam, wi)
        out.append(dict(case=nm, train_days=N, tr_shift=p["tr_shift"], cap_in=p["cap_in"], lam=lam, lam_edge=edge, U=U, **fc.score(q, U_, wi)))
    return out


if __name__ == "__main__":
    fc.prep()
    with Pool(4) as pool:
        R = pool.map(ev, SPECS, chunksize=2)
    T = pd.DataFrame([r for rr in R for r in rr]); T.to_csv(fc.OUT / "fine_501.csv", index=False)
    S = pd.read_csv(fc.OUT / "summary.csv", dtype={"unit": str}); S = S[S.unit == U_]
    B = []
    for (nm, N), g in T.groupby(["case", "train_days"]):
        bt = g.loc[g.train_rmse.idxmin()]; bo = g.loc[g.test_rmse.idxmin()]
        base = S[(S.train_days == N) & (S.case == "lam")].iloc[0]; hfm = S[(S.train_days == N) & (S.case == "hfm")].iloc[0]
        B.append(dict(case=nm, train_days=N, tr_shift=bt.tr_shift, cap_in=bt.cap_in, lam=bt.lam, U=bt.U, train_rmse=bt.train_rmse,
                      test_rmse=bt.test_rmse, test_rmse_1h=bt.test_rmse_1h, test_bias=bt.test_bias, lam_only_test=base.test_rmse, hfm_test=hfm.test_rmse,
                      testbest_tr_shift=bo.tr_shift, testbest_cap_in=bo.cap_in, testbest_rmse=bo.test_rmse))
    B = pd.DataFrame(B); B.to_csv(fc.OUT / "fine_501_best.csv", index=False)
    pd.set_option("display.width", 250); print(B.round(4).to_string(index=False))

    matplotlib, plt = fc._plt()
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    for i, N in enumerate(fc.TRAINS):
        G = T[T.train_days == N]; hfm = B[(B.train_days == N)].hfm_test.iloc[0]; lo = B[(B.train_days == N)].lam_only_test.iloc[0]
        for j, (nm, x, xl) in enumerate([("tr_shift", "tr_shift", "복사온도 시간 이동 (분)"), ("cap_in", "cap_in", "안쪽 층 열용량 배수")]):
            a = ax[i, j]; g = G[G.case == nm].sort_values(x); bt = g.loc[g.train_rmse.idxmin()]
            a.plot(g[x], g.train_rmse, "o-", ms=3, color="#257de0", label="학습 RMSE")
            a.plot(g[x], g.test_rmse, "o-", ms=3, color="#f47230", label="검증 RMSE")
            a.axvline(bt[x], color="#257de0", ls=":", lw=1); a.axhline(lo, color="#888888", ls="--", lw=1, label=f"λ 보정만 검증 {lo:.3f}")
            a.axhline(hfm, color="#00b894", ls=":", lw=1, label=f"기준 (열류계법 U) 검증 {hfm:.3f}")
            a.set_title(f"학습 {N}일: 고른 값 {bt[x]:g} → 검증 {bt.test_rmse:.3f}", loc="left", fontsize=10)
            a.set_xlabel(xl); a.set_ylabel("RMSE, W/m²"); a.grid(alpha=.25); a.legend(frameon=False, fontsize=8)
            for s_ in ("top", "right"): a.spines[s_].set_visible(False)
        a = ax[i, 2]; g = G[G.case == "tr_cap"]; P = g.pivot_table(index="cap_in", columns="tr_shift", values="test_rmse")
        m = a.pcolormesh(P.columns, P.index, P.values, cmap="Blues_r", shading="nearest"); fig.colorbar(m, ax=a, fraction=.046)
        bt = g.loc[g.train_rmse.idxmin()]; bo = g.loc[g.test_rmse.idxmin()]
        a.plot(bt.tr_shift, bt.cap_in, "o", ms=10, mfc="none", mec="#f47230", mew=2, label=f"학습으로 고른 값 (검증 {bt.test_rmse:.3f})")
        a.plot(bo.tr_shift, bo.cap_in, "x", ms=10, color="#191919", mew=2, label=f"검증 최선 ({bo.test_rmse:.3f})")
        a.set_xlabel("복사온도 시간 이동 (분)"); a.set_ylabel("열용량 배수"); a.legend(frameon=True, fontsize=7.5, loc="upper left")
        a.set_title(f"학습 {N}일: 조합의 검증 RMSE", loc="left", fontsize=10)
    fig.suptitle("501호 촘촘한 격자 (복사온도 이동 5분, 열용량 0.025 간격, 값마다 λ 다시 맞춤, 검증 8일째~)", fontsize=12)
    fig.tight_layout(); fig.savefig(fc.OUT / "fig_fine_501.png", dpi=140); plt.close(fig)

    D = pd.read_csv(fc.OUT / f"pred_{U_}_train3.csv", index_col=0); d = mv.get(U_, True)[0]; mask = ep.data(U_)[5]
    bt = B[(B.case == "tr_cap") & (B.train_days == 3)].iloc[0]
    q, _ = fc.predict(U_, {**ep.DEF, "tr_shift": bt.tr_shift, "cap_in": bt.cap_in}, bt.lam, 0)
    df = pd.DataFrame({"meas": D.meas.values, "hfm": D.hfm.values, "lam": D.lam.values, "fine": np.where(mask, q, np.nan)}, index=d.index).resample("30min").mean()
    fig, a = plt.subplots(figsize=(13, 4.6))
    a.axvspan(d.index[0], d.index[0] + pd.Timedelta(days=3), color="#257de0", alpha=.08, lw=0)
    a.axvspan(d.index[0] + pd.Timedelta(days=fc.TEST0), d.index[-1], color="#f47230", alpha=.06, lw=0)
    s3 = S[S.train_days == 3]
    lab = {"meas": "실측", "hfm": f"열류계법 U → λ 역산 (보정 없음, 기준)  검증 RMSE {s3[s3.case == 'hfm'].test_rmse.iloc[0]:.2f}",
           "lam": f"λ 보정  검증 RMSE {s3[s3.case == 'lam'].test_rmse.iloc[0]:.2f}",
           "fine": f"λ + 복사온도 {bt.tr_shift:+g}분 + 열용량 {bt.cap_in:g}배 (촘촘한 격자)  검증 RMSE {bt.test_rmse:.2f}"}
    for k, c in [("meas", "#191919"), ("hfm", "#00b894"), ("lam", "#257de0"), ("fine", "#c2185b")]:
        a.plot(df.index, df[k], color=c, lw=1.7 if k == "meas" else 1.2, label=lab[k])
    a.set_ylabel("열류 q, W/m²"); a.grid(alpha=.25); a.legend(frameon=False, fontsize=8.5, loc="lower left", ncol=2)
    a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d")); a.set_title("501호: 첫 3일로 정하고 그대로 예측 (30분 평균 표시)", loc="left")
    for s_ in ("top", "right"): a.spines[s_].set_visible(False)
    fig.tight_layout(); fig.savefig(fc.OUT / "fig_flux_501_fine.png", dpi=150); plt.close(fig)
