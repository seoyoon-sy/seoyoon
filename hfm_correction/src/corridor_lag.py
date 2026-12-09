"""복도 쪽 시간 지연 시험: 복도 온도(공기 + 복사) 지연 to_lag, 복도 복사온도만 지연 tro_lag.
세 호실 공통으로 보이는 며칠 단위 어긋남(12/26~27 모델 높음, 12/30·1/2 모델 낮음)이 줄어드는지 본다.
틀은 final_compare 와 같음: 학습 첫 3일, 검증 8일째부터, 값마다 λ 다시 맞춤 (results/final/grid.csv 를 먼저 만들어야 함).
그림: fig_corridor_lag.png (지연별 학습·검증 RMSE, 날짜별 평균 오차), fig_flux_train3_corridor.png
실행: python src/corridor_lag.py"""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import make_voltra_delta as mv
import explore_params as ep
import final_compare as fc
from calibrate_cap import parabola

N, WI = 3, 0; VS = ["to_lag", "tro_lag"]
FIX = dict(to_lag=120.0, tro_lag=240.0)   # 그림용 고정 값: 501 검증 최선 근처 (3일 학습은 세 호실 모두 0 을 고름)


def one(a):
    u, nm, v, lam = a
    q, U = fc.predict(u, {**ep.DEF, nm: v}, lam, WI); s = fc.score(q, u, WI)
    d = mv.get(u, True)[0]; m = ep.data(u)[5]; r = pd.Series(np.where(m, q - ep.data(u)[2], np.nan), index=d.index)
    return dict(unit=u, var=nm, value=v, lam=lam, U=U, **s), r.groupby(r.index.date).mean(), q


if __name__ == "__main__":
    fc.prep(); G = pd.read_csv(fc.OUT / "grid.csv", dtype={"unit": str})
    jobs = []
    for u in ep.UNITS:
        for nm in VS:
            for v, g in G[(G.unit == u) & (G["var"] == nm)].groupby("value"):
                g = g.sort_values("lam"); lam, _, _ = parabola(g.lam.values, g[f"sse{N}"].values); jobs.append((u, nm, float(v), float(lam)))
    with Pool(4) as pool:
        R = pool.map(one, jobs)
    T = pd.DataFrame([r[0] for r in R]); T.to_csv(fc.OUT / "corridor_lag.csv", index=False)
    Dd = {(j[0], j[1], j[2]): r[1] for j, r in zip(jobs, R)}
    S = pd.read_csv(fc.OUT / "summary.csv", dtype={"unit": str}); S = S[S.train_days == N]
    matplotlib, plt = fc._plt()
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    for j, u in enumerate(ep.UNITS):
        a = ax[0, j]; base = S[(S.unit == u) & (S.case == "lam")].iloc[0]; hfm = S[(S.unit == u) & (S.case == "hfm")].iloc[0]
        for nm, ls in zip(VS, ["-", "--"]):
            g = T[(T.unit == u) & (T["var"] == nm)].sort_values("value"); x = np.maximum(g.value / 60, 0.25)
            a.plot(x, g.train_rmse, ls, marker="o", ms=3, color="#257de0", label=f"학습 RMSE: {fc.CNAME[nm][4:]}")
            a.plot(x, g.test_rmse, ls, marker="o", ms=3, color="#f47230", label=f"검증 RMSE: {fc.CNAME[nm][4:]}")
            b = S[(S.unit == u) & (S.case == nm)].iloc[0]
            a.plot(max(b.value / 60, .25), b.test_rmse, "*", ms=13, color="#f47230" if nm == "to_lag" else "#b4501b", mec="white", zorder=4)
        a.axhline(hfm.test_rmse, color="#00b894", lw=1, ls=":", label=f"기준 (열류계법 U, 보정 없음) 검증 {hfm.test_rmse:.2f}")
        a.set_xscale("log"); a.set_xticks([.25, 1, 4, 12, 24, 72]); a.set_xticklabels(["0", "1", "4", "12", "24", "72"])
        a.set_xlabel("복도 쪽 지연 τ (시간)"); a.set_ylabel("RMSE, W/m²"); a.grid(alpha=.25)
        a.set_title(f"{u}호: ★ = 학습 3일로 고른 값", loc="left", fontsize=10)
        if j == 0: a.legend(frameon=False, fontsize=7.5)
        for s_ in ("top", "right"): a.spines[s_].set_visible(False)
        b = ax[1, j]; keys = [("lam", 0.0)] + [(nm, FIX[nm]) for nm in VS]
        days = None
        for k, (nm, v) in enumerate(keys):
            ser = Dd[(u, "to_lag", 0.0)] if nm == "lam" else Dd[(u, nm, v)]
            ser = ser.dropna(); days = ser.index if days is None else days
            x = np.arange(len(ser)) + (k - 1) * .27
            b.bar(x, ser.values, .25, color=fc.COL[nm], label=("λ 보정만 (3일 학습이 고른 것 = 지연 0)" if nm == "lam" else f"{fc.CNAME[nm][4:]} {v / 60:g}시간 (고정)"))
        b.axhline(0, color="#191919", lw=.8); b.set_xticks(np.arange(len(days))); b.set_xticklabels([f"{d.month}/{d.day}" for d in days], fontsize=8, rotation=45)
        b.axvspan(-.5, 2.5, color="#257de0", alpha=.08, lw=0); b.set_ylabel("하루 평균 (모델 - 실측), W/m²"); b.grid(axis="y", alpha=.25)
        b.set_title(f"{u}호 날짜별 평균 오차 (파란 바탕 = 학습 3일)", loc="left", fontsize=10); b.legend(frameon=False, fontsize=7.5)
        for s_ in ("top", "right"): b.spines[s_].set_visible(False)
    fig.suptitle("복도 쪽 시간 지연: 복도 온도(공기 + 복사) 지연 (실선) / 복도 복사온도만 지연 (점선). 값마다 λ 다시 맞춤. 아래: 지연 2·4시간으로 고정했을 때", fontsize=12)
    fig.tight_layout(); fig.savefig(fc.OUT / "fig_corridor_lag.png", dpi=140); plt.close(fig)
    P, S2 = {}, S.copy()
    for u in ep.UNITS:
        D = pd.read_csv(fc.OUT / f"pred_{u}_train{N}.csv", index_col=0); P[(u, N)] = {k: D[k].values for k in ["meas", "hfm", "lam"]}
        for nm in VS:
            k = [i for i, jb in enumerate(jobs) if jb[0] == u and jb[1] == nm and jb[2] == FIX[nm]][0]; P[(u, N)][nm] = R[k][2]
            r0 = R[k][0]; m = (S2.unit == u) & (S2.case == nm)
            S2.loc[m, ["value", "lam", "U", "test_rmse"]] = [FIX[nm], r0["lam"], r0["U"], r0["test_rmse"]]
    fc.plot_flux(N, P, S2, ["meas", "hfm", "lam", "to_lag", "tro_lag"], "fig_flux_train3_corridor.png")
    pd.set_option("display.width", 200); print(T.round(4).to_string(index=False))
