"""최종 정리: 학습 3일 vs 7일, 검증은 둘 다 8일째(12/28 무렵)부터 끝까지로 같게.
경우 (모두 학습 기간에서만 정함, λ 는 값마다 다시 맞춤, 초기 상태 모드 2개도 학습 기간에서 맞춤):
  hfm      : 열류계법(평균법) U = Σq/ΣΔT → 그 U 가 나오는 λ 로 시뮬레이션 (λ 를 열류에 맞추지 않음)
  lam      : λ 만 맞춤 (경계조건 기본값)
  tr_shift : λ + 실내 복사온도 시간 이동 (바닥 난방 복사가 공기보다 앞섬)
  ti_off   : λ + 실내 온도 상수 오프셋 (공기 + 복사)
실행: python src/final_compare.py    결과: results/final/summary.csv, pred_<세대>.csv, fig_flux_train{3,7}.png, fig_summary.png"""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import make_voltra_delta as mv
import explore_params as ep
from calibrate_cap import parabola

OUT = ep.OUT.parent / "final"; OUT.mkdir(parents=True, exist_ok=True)
TRAINS = [3, 7]; TEST0 = 7.0
LAMS = np.round(np.linspace(0.04, 0.16, 15), 4)
VARS = dict(tr_shift=np.arange(-180, 1, 15.), ti_off=np.round(np.arange(-1.5, 1.51, 0.25), 2))


def prep():
    for u in ep.UNITS:
        d, mask, _ = mv.get(u, True); day = np.arange(len(d)) * mv.DT / 86400
        Ti, To = ep.cd.smooth(d.Ti.values), ep.cd.smooth(d.To.values)
        ep._D[u] = (Ti, To, d.q.values, [mask & (day < N) for N in TRAINS], mask & (day >= TEST0), mask)


def task(a):
    u, p, lam = a; q0, X, U = ep.sim(u, p, lam); qm, trs = ep.data(u)[2], ep.data(u)[3]
    return [ep.fitw(q0, X, qm, tr)[1] for tr in trs], U


def predict(u, p, lam, wi):
    q0, X, U = ep.sim(u, p, lam); q, _ = ep.fitw(q0, X, ep.data(u)[2], ep.data(u)[3][wi]); return q, U


def score(q, u, wi):
    Ti, To, qm, trs, te, mask = ep.data(u); r = q - qm
    h = np.nanstd(pd.Series(np.where(te, r, np.nan)).rolling(60, center=True, min_periods=30).mean())
    return dict(train_rmse=float(np.sqrt(np.mean(r[trs[wi]] ** 2))), test_rmse=float(np.sqrt(np.mean(r[te] ** 2))),
                test_rmse_1h=float(h), test_bias=float(np.mean(r[te])))


def plot_flux(N, P, S):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "WenQuanYi Zen Hei"; plt.rcParams["axes.unicode_minus"] = False
    COL = {"meas": "#191919", "hfm": "#00b894", "lam": "#257de0", "tr_shift": "#f47230"}
    NAME = {"meas": "실측", "hfm": "열류계법 U → λ 역산", "lam": "λ 보정", "tr_shift": "λ + 복사온도 시간 이동"}
    fig, ax = plt.subplots(len(ep.UNITS), 1, figsize=(13, 10.5), sharex=True)
    for a, u in zip(ax, ep.UNITS):
        d = mv.get(u, True)[0]; mask = ep.data(u)[5]
        df = pd.DataFrame({k: np.where(mask, v, np.nan) for k, v in P[(u, N)].items()}, index=d.index).resample("30min").mean()
        a.axvspan(d.index[0], d.index[0] + pd.Timedelta(days=N), color="#257de0", alpha=.08, lw=0)
        a.axvspan(d.index[0] + pd.Timedelta(days=TEST0), d.index[-1], color="#f47230", alpha=.06, lw=0)
        for k in ("meas", "hfm", "lam", "tr_shift"):
            lab = NAME[k]
            if k != "meas":
                s = S[(S.unit == u) & (S.train_days == N) & (S.case == k)].iloc[0]
                lab += f"  U {s.U:.3f}, λ {s.lam:.3f}" + (f", 이동 {s.value:+.0f}분" if k == "tr_shift" else "") + f"  →  검증 RMSE {s.test_rmse:.2f}"
            a.plot(df.index, df[k], color=COL[k], lw=1.7 if k == "meas" else 1.2, label=lab, zorder=3 if k == "meas" else 2)
        top = np.nanmax(df.values)
        a.text(d.index[0] + pd.Timedelta(hours=3), top, f"학습 {N}일", fontsize=9, color="#1757ac", va="top")
        a.text(d.index[0] + pd.Timedelta(days=TEST0, hours=3), top, "검증 기간", fontsize=9, color="#b4501b", va="top")
        a.set_title(f"{u}호", fontsize=11, loc="left"); a.set_ylabel("열류 q, W/m²"); a.grid(alpha=.25)
        a.legend(frameon=False, fontsize=8.5, loc="lower left", ncol=2)
        for s in ("top", "right"): a.spines[s].set_visible(False)
    ax[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d"))
    fig.suptitle(f"첫 {N}일 열류로만 정하고 그대로 예측 (30분 평균 표시, RMSE 는 1분 값·검증 기간 {int(TEST0)+1}일째~)", fontsize=12)
    fig.tight_layout(); fig.savefig(OUT / f"fig_flux_train{N}.png", dpi=150); plt.close(fig)


def plot_summary(S):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "WenQuanYi Zen Hei"; plt.rcParams["axes.unicode_minus"] = False
    cases = ["hfm", "lam", "ti_off", "tr_shift"]; NM = ["열류계법 U\n→ λ 역산", "λ 보정", "λ + 실내온도\n오프셋", "λ + 복사온도\n시간 이동"]
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.5))
    for j, u in enumerate(ep.UNITS):
        for i, (col, yl) in enumerate([("test_rmse", "검증 RMSE, W/m²"), ("U", "U, W/m²K")]):
            a = ax[i, j]; x = np.arange(len(cases))
            for k, (N, c) in enumerate(zip(TRAINS, ["#9ec5f0", "#1757ac"])):
                v = [S[(S.unit == u) & (S.train_days == N) & (S.case == cs)][col].iloc[0] for cs in cases]
                b = a.bar(x + (k - .5) * .38, v, .36, color=c, label=f"학습 {N}일")
                for xx, vv in zip(x + (k - .5) * .38, v): a.text(xx, vv, f"{vv:.2f}" if col == "test_rmse" else f"{vv:.3f}", ha="center", va="bottom", fontsize=7.5)
            a.set_xticks(x); a.set_xticklabels(NM, fontsize=8.5); a.set_ylabel(yl); a.grid(axis="y", alpha=.25)
            for s in ("top", "right"): a.spines[s].set_visible(False)
            if col == "U": lo = S[S.unit == u].U.min(); hi = S[S.unit == u].U.max(); a.set_ylim(lo - .05, hi + .04)
            a.set_title(f"{u}호 " + ("검증 열류 오차 (낮을수록 좋음)" if i == 0 else "구한 U"), loc="left", fontsize=10)
            if i == 0 and j == 0: a.legend(frameon=False, fontsize=9)
    fig.suptitle(f"학습 3일 vs 7일 (검증은 둘 다 {int(TEST0)+1}일째부터 끝까지)", fontsize=12)
    fig.tight_layout(); fig.savefig(OUT / "fig_summary.png", dpi=140); plt.close(fig)


if __name__ == "__main__":
    prep()
    jobs = [(u, {**ep.DEF}, l, "lam", 0.0) for u in ep.UNITS for l in LAMS]
    jobs += [(u, {**ep.DEF, nm: float(v)}, l, nm, float(v)) for u in ep.UNITS for nm, G in VARS.items() for v in G if v != 0 for l in LAMS]
    with Pool(4) as pool:
        R = pool.map(task, [j[:3] for j in jobs], chunksize=4)
    df = pd.DataFrame([dict(unit=j[0], var=j[3], value=j[4], lam=j[2], U=r[1], **{f"sse{N}": r[0][k] for k, N in enumerate(TRAINS)}) for j, r in zip(jobs, R)])
    base = df[df["var"] == "lam"].copy()
    for nm in VARS: df = pd.concat([df, base.assign(var=nm)])
    df.to_csv(OUT / "grid.csv", index=False)
    rows, P = [], {}
    for u in ep.UNITS:
        for wi, N in enumerate(TRAINS):
            qm = ep.data(u)[2]; tr = ep.data(u)[3][wi]; Ti, To = ep.data(u)[:2]; dT = Ti - To
            P[(u, N)] = {"meas": qm}
            g = base[base.unit == u].sort_values("lam")
            Ua = qm[tr].sum() / dT[tr].sum(); lam_h = float(np.interp(Ua, g.U.values, g.lam.values))
            q, U = predict(u, ep.DEF, lam_h, wi); P[(u, N)]["hfm"] = q
            rows.append(dict(unit=u, train_days=N, case="hfm", value=np.nan, lam=lam_h, U=Ua, **score(q, u, wi)))
            lam, _, edge = parabola(g.lam.values, g[f"sse{N}"].values); q, U = predict(u, ep.DEF, lam, wi); P[(u, N)]["lam"] = q
            rows.append(dict(unit=u, train_days=N, case="lam", value=0.0, lam=lam, lam_edge=edge, U=U, **score(q, u, wi)))
            for nm in VARS:
                G = df[(df.unit == u) & (df["var"] == nm)]
                best = None
                for v, gv in G.groupby("value"):
                    gv = gv.sort_values("lam"); lam, s, edge = parabola(gv.lam.values, gv[f"sse{N}"].values)
                    if best is None or s < best[2]: best = (v, lam, s, edge)
                v, lam, _, edge = best; p = {**ep.DEF, nm: v}; q, U = predict(u, p, lam, wi); P[(u, N)][nm] = q
                rows.append(dict(unit=u, train_days=N, case=nm, value=v, lam=lam, lam_edge=edge, U=U, **score(q, u, wi)))
            d = mv.get(u, True)[0]; m = ep.data(u)[5]
            pd.DataFrame({k: np.where(m, x, np.nan) for k, x in P[(u, N)].items()}, index=d.index).assign(
                train=tr.astype(int), test=ep.data(u)[4].astype(int)).to_csv(OUT / f"pred_{u}_train{N}.csv", float_format="%.4f")
        print(u, "done", flush=True)
    S = pd.DataFrame(rows); S.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 220); print(S.round(4).to_string(index=False))
    for N in TRAINS: plot_flux(N, P, S)
    plot_summary(S)
