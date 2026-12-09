"""최종 정리: 학습 3일 vs 7일, 검증은 둘 다 8일째(12/28 무렵)부터 끝까지로 같게.
경우 (모두 학습 기간에서만 정함, λ 는 값마다 다시 맞춤, 초기 상태 모드 2개도 학습 기간에서 맞춤):
  hfm      : 열류계법(평균법) U = Σq/ΣΔT → 그 U 가 나오는 λ 로 시뮬레이션 (λ 를 열류에 맞추지 않음)
  lam      : λ 만 맞춤 (경계조건 기본값)
  tr_shift : λ + 실내 복사온도 시간 이동 (바닥 난방 복사가 공기보다 앞섬)
  ti_off   : λ + 실내 온도 상수 오프셋 (공기 + 복사)
  shift_ti : λ + 실내 온도 시간 이동 (공기 + 복사 함께)            ┐ 추가 후보 2개. 최종 비교(검증 8일째~)에서 어느 호실도 나빠지지 않은 것만 추천:
  cap_in   : λ + 단열재 안쪽 층(벽돌 + 석고보드) 열용량 배수 (비교용) ┘ cap_in 통과 (501 은 1.0 을 골라 그대로), shift_ti 는 501 에서 -0.7 % 라 탈락
롤링 U: 학습 3일 경우로, 열류계법 U = Σq/ΣΔT 를 누적·24시간 이동 창으로 (측정 그대로 / 모델 열 저장분 뺀 q, 실내 환경온도 차).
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
LAGS = np.array([0, 30, 60, 120, 240, 360, 480, 720, 960, 1440, 2160, 2880, 4320.])   # 복도 쪽 지연 τ (분), 3일까지
VARS = dict(tr_shift=np.arange(-180, 1, 15.), ti_off=np.round(np.arange(-1.5, 1.51, 0.25), 2),
            shift_ti=np.arange(-120, 31, 10.), cap_in=np.round(np.geomspace(0.25, 4, 17), 3),
            to_lag=LAGS, tro_lag=LAGS)
COMBO = dict(tr_cap=("tr_shift", np.arange(-120, 1, 15.), "cap_in", np.array([0.35, 0.45, 0.55, 0.7, 0.85, 1.0, 1.2])))   # 두 변수 함께
CASES = ["hfm", "lam", "ti_off", "tr_shift", "shift_ti", "cap_in", "tr_cap"]
CNAME = {"hfm": "열류계법 U → λ 역산", "lam": "λ 보정", "ti_off": "λ + 실내온도 오프셋", "tr_shift": "λ + 복사온도 시간 이동",
         "shift_ti": "λ + 실내온도 시간 이동", "cap_in": "λ + 안쪽 층 열용량",
         "tr_cap": "λ + 복사온도 시간 이동 + 안쪽 층 열용량", "to_lag": "λ + 복도 온도 지연", "tro_lag": "λ + 복도 복사온도 지연"}
UNIT_OF = dict(tr_shift="분", shift_ti="분", ti_off=" K", cap_in="배", to_lag="분", tro_lag="분")


def params(case, s):
    """요약 줄 s 의 값 → 모델 변수."""
    if case in VARS: return {**ep.DEF, case: float(s.value)}
    if case in COMBO: a, _, b, _ = COMBO[case]; return {**ep.DEF, a: float(s.value), b: float(s.value2)}
    return {**ep.DEF}


def vlabel(case, s):
    if case in UNIT_OF: return f", {s.value:+g}{UNIT_OF[case]}"
    if case == "tr_cap": return f", {s.value:+g}분, 열용량 {s.value2:g}배"
    return ""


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


COL = {"meas": "#191919", "hfm": "#00b894", "lam": "#257de0", "tr_shift": "#f47230", "shift_ti": "#6a4ce2", "cap_in": "#c98a00", "ti_off": "#888888", "tr_cap": "#c2185b", "to_lag": "#6a4ce2", "tro_lag": "#00a3d9"}


def _plt():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "WenQuanYi Zen Hei"; plt.rcParams["axes.unicode_minus"] = False
    return matplotlib, plt


def plot_flux(N, P, S, keys, fname):
    matplotlib, plt = _plt()
    fig, ax = plt.subplots(len(ep.UNITS), 1, figsize=(13, 10.5), sharex=True)
    for a, u in zip(ax, ep.UNITS):
        d = mv.get(u, True)[0]; mask = ep.data(u)[5]
        df = pd.DataFrame({k: np.where(mask, v, np.nan) for k, v in P[(u, N)].items()}, index=d.index).resample("30min").mean()
        a.axvspan(d.index[0], d.index[0] + pd.Timedelta(days=N), color="#257de0", alpha=.08, lw=0)
        a.axvspan(d.index[0] + pd.Timedelta(days=TEST0), d.index[-1], color="#f47230", alpha=.06, lw=0)
        for k in keys:
            lab = "실측" if k == "meas" else CNAME[k] + (" (보정 없음, 기준)" if k == "hfm" else "")
            if k != "meas":
                s = S[(S.unit == u) & (S.train_days == N) & (S.case == k)].iloc[0]
                lab += f"  U {s.U:.3f}, λ {s.lam:.3f}" + vlabel(k, s) + f"  →  검증 RMSE {s.test_rmse:.2f}"
            a.plot(df.index, df[k], color=COL[k], lw=1.7 if k == "meas" else 1.2, label=lab, zorder=3 if k == "meas" else 2)
        top = np.nanmax(df[keys].values)
        a.text(d.index[0] + pd.Timedelta(hours=3), top, f"학습 {N}일", fontsize=9, color="#1757ac", va="top")
        a.text(d.index[0] + pd.Timedelta(days=TEST0, hours=3), top, "검증 기간", fontsize=9, color="#b4501b", va="top")
        a.set_title(f"{u}호", fontsize=11, loc="left"); a.set_ylabel("열류 q, W/m²"); a.grid(alpha=.25)
        a.legend(frameon=False, fontsize=8.5, loc="lower left", ncol=2)
        for s in ("top", "right"): a.spines[s].set_visible(False)
    ax[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d"))
    fig.suptitle(f"첫 {N}일 열류로만 정하고 그대로 예측 (30분 평균 표시, RMSE 는 1분 값·검증 기간 {int(TEST0)+1}일째~)", fontsize=12)
    fig.tight_layout(); fig.savefig(OUT / fname, dpi=150); plt.close(fig)


def plot_summary(S):
    matplotlib, plt = _plt()
    NM = {"hfm": "열류계법 U\n→ λ 역산", "lam": "λ 보정", "ti_off": "+ 실내온도\n오프셋", "tr_shift": "+ 복사온도\n시간 이동",
          "shift_ti": "+ 실내온도\n시간 이동", "cap_in": "+ 안쪽 층\n열용량",
          "tr_cap": "+ 복사온도 이동\n+ 열용량"}
    fig, ax = plt.subplots(2, 3, figsize=(18, 8))
    for j, u in enumerate(ep.UNITS):
        for i, (col, yl) in enumerate([("test_rmse", "검증 RMSE, W/m²"), ("U", "U, W/m²K")]):
            a = ax[i, j]; x = np.arange(len(CASES))
            for k, (N, c) in enumerate(zip(TRAINS, ["#9ec5f0", "#1757ac"])):
                v = [S[(S.unit == u) & (S.train_days == N) & (S.case == cs)][col].iloc[0] for cs in CASES]
                a.bar(x + (k - .5) * .38, v, .36, color=c, label=f"학습 {N}일")
                for xx, vv in zip(x + (k - .5) * .38, v): a.text(xx, vv, f"{vv:.2f}" if col == "test_rmse" else f"{vv:.3f}", ha="center", va="bottom", fontsize=7)
            a.set_xticks(x); a.set_xticklabels([NM[c] for c in CASES], fontsize=8); a.set_ylabel(yl); a.grid(axis="y", alpha=.25)
            for s in ("top", "right"): a.spines[s].set_visible(False)
            if col == "U": lo = S[S.unit == u].U.min(); hi = S[S.unit == u].U.max(); a.set_ylim(lo - .05, hi + .04)
            a.set_title(f"{u}호 " + ("검증 열류 오차 (낮을수록 좋음)" if i == 0 else "구한 U"), loc="left", fontsize=10)
            if i == 0 and j == 0: a.legend(frameon=False, fontsize=9)
    fig.suptitle(f"학습 3일 vs 7일 (검증은 둘 다 {int(TEST0)+1}일째부터 끝까지, '+' 는 λ 보정에 더한 것)", fontsize=12)
    fig.tight_layout(); fig.savefig(OUT / "fig_summary.png", dpi=140); plt.close(fig)


def rolling(S, N=3):
    """학습 N일 경우의 열류계법 롤링 U: 측정 그대로 vs 모델 열 저장분을 뺀 q (실내 환경온도 차)."""
    import rolling_u as ru
    matplotlib, plt = _plt(); rows = []
    keys = ["raw", "lam", "tr_shift", "cap_in", "tr_cap"]
    NAME = {"raw": "측정 그대로 (q / 공기온도 차)", "lam": "λ 보정: 저장분 뺀 q", "tr_shift": "+ 복사온도 시간 이동",
            "shift_ti": "+ 실내온도 시간 이동", "cap_in": "+ 안쪽 층 열용량", "tr_cap": "+ 복사온도 이동 + 열용량"}
    C = {**COL, "raw": "#191919"}
    fig, ax = plt.subplots(2, 3, figsize=(15, 7.5), sharex="col")
    for j, u in enumerate(ep.UNITS):
        d = mv.get(u, True)[0]; t = d.index
        for k in keys:
            s = S[(S.unit == u) & (S.train_days == N) & (S.case == ("lam" if k == "raw" else k))].iloc[0]
            p = params("lam" if k == "raw" else k, s)
            dT, qm, qs, U, mask = ru.series(u, p, float(s.lam))
            q, dd = (qm, ep.data(u)[0] - ep.data(u)[1]) if k == "raw" else (qs, dT)
            cum, r24 = ru.roll(q, dd, mask); st = ru.stats(cum, r24, mask)
            rows.append(dict(unit=u, case=k, value=s.value if k != "raw" else np.nan, value2=s.get("value2", np.nan), lam=s.lam, U_model=U, **st))
            lab = NAME[k] + f"  (24h U 표준편차 {st['r24_std']:.3f})"
            ax[0, j].plot(t, cum, color=C[k], lw=1.6 if k == "raw" else 1.1, label=lab)
            ax[1, j].plot(t, r24, color=C[k], lw=1.6 if k == "raw" else 1.1)
        for i in (0, 1):
            a = ax[i, j]; a.grid(alpha=.25); a.axvspan(t[0], t[0] + pd.Timedelta(days=N), color="#257de0", alpha=.08, lw=0)
            for s in ("top", "right"): a.spines[s].set_visible(False)
        ax[0, j].set_title(f"{u}호 누적 U (측정 시작부터)", loc="left", fontsize=10); ax[1, j].set_title(f"{u}호 24시간 이동 U", loc="left", fontsize=10)
        ax[0, j].legend(frameon=False, fontsize=7.2, loc="upper right"); ax[1, j].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d"))
        v = np.concatenate([l.get_ydata()[1440:] for l in ax[1, j].lines]); v = v[np.isfinite(v)]
        ax[1, j].set_ylim(np.percentile(v, 0.5) - .03, np.percentile(v, 99.5) + .03)
        v = np.concatenate([l.get_ydata()[720:] for l in ax[0, j].lines]); v = v[np.isfinite(v)]
        ax[0, j].set_ylim(np.percentile(v, 0.5) - .03, np.percentile(v, 99.5) + .06)
    ax[0, 0].set_ylabel("U, W/m²K"); ax[1, 0].set_ylabel("U, W/m²K")
    fig.suptitle(f"열류계법 U (Σq/ΣΔT) 의 안정성: 보정값은 첫 {N}일로 정함 (파란 바탕)", fontsize=12)
    fig.tight_layout(); fig.savefig(OUT / f"fig_rolling_train{N}.png", dpi=140); plt.close(fig)
    R = pd.DataFrame(rows); R.to_csv(OUT / f"rolling_train{N}.csv", index=False); print(R.round(4).to_string(index=False))


if __name__ == "__main__":
    prep()
    old = pd.read_csv(OUT / "grid.csv", dtype={"unit": str}) if (OUT / "grid.csv").exists() else pd.DataFrame(columns=["var"])
    done = set(old["var"]); jobs = [(u, {**ep.DEF}, l, "lam", 0.0) for u in ep.UNITS for l in LAMS] if "lam" not in done else []
    jobs += [(u, {**ep.DEF, nm: float(v)}, l, nm, float(v)) for u in ep.UNITS for nm, G in VARS.items() if nm not in done
             for v in G if v != ep.DEF[nm] for l in LAMS]
    for nm, (a, Ga, b, Gb) in COMBO.items():
        if nm in done: continue
        jobs += [(u, {**ep.DEF, a: float(va), b: float(vb)}, l, nm, float(va), float(vb)) for u in ep.UNITS for va in Ga for vb in Gb
                 if not (va == ep.DEF[a] and vb == ep.DEF[b]) for l in LAMS]
    with Pool(4) as pool:
        R = pool.map(task, [j[:3] for j in jobs], chunksize=4)
    new = pd.DataFrame([dict(unit=j[0], var=j[3], value=j[4], value2=j[5] if len(j) > 5 else np.nan, lam=j[2], U=r[1], **{f"sse{N}": r[0][k] for k, N in enumerate(TRAINS)}) for j, r in zip(jobs, R)])
    df = pd.concat([old, new]) if len(old) else new; df["unit"] = df.unit.astype(str)
    base = df[df["var"] == "lam"].copy()
    for nm in VARS:
        if not ((df["var"] == nm) & np.isclose(df.value, ep.DEF[nm])).any(): df = pd.concat([df, base.assign(var=nm, value=ep.DEF[nm])])
    if "value2" not in df: df["value2"] = np.nan
    for nm, (a, _, b, _) in COMBO.items():
        if not ((df["var"] == nm) & np.isclose(df.value, ep.DEF[a]) & np.isclose(df.value2, ep.DEF[b])).any():
            df = pd.concat([df, base.assign(var=nm, value=ep.DEF[a], value2=ep.DEF[b])])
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
            for nm, (va_, _, vb_, _) in COMBO.items():
                G = df[(df.unit == u) & (df["var"] == nm)]; best = None
                for (v1, v2), gv in G.groupby(["value", "value2"]):
                    gv = gv.sort_values("lam"); lam, s, edge = parabola(gv.lam.values, gv[f"sse{N}"].values)
                    if best is None or s < best[3]: best = (v1, v2, lam, s, edge)
                v1, v2, lam, _, edge = best; q, U = predict(u, {**ep.DEF, va_: v1, vb_: v2}, lam, wi); P[(u, N)][nm] = q
                rows.append(dict(unit=u, train_days=N, case=nm, value=v1, value2=v2, lam=lam, lam_edge=edge, U=U, **score(q, u, wi)))
            d = mv.get(u, True)[0]; m = ep.data(u)[5]
            pd.DataFrame({k: np.where(m, x, np.nan) for k, x in P[(u, N)].items()}, index=d.index).assign(
                train=tr.astype(int), test=ep.data(u)[4].astype(int)).to_csv(OUT / f"pred_{u}_train{N}.csv", float_format="%.4f")
        print(u, "done", flush=True)
    S = pd.DataFrame(rows); S.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 220); print(S.round(4).to_string(index=False))
    for N in TRAINS:
        plot_flux(N, P, S, ["meas", "hfm", "lam", "tr_shift"], f"fig_flux_train{N}.png")
        plot_flux(N, P, S, ["meas", "hfm", "tr_shift", "cap_in"], f"fig_flux_train{N}_top.png")
        plot_flux(N, P, S, ["meas", "hfm", "tr_shift", "tr_cap"], f"fig_flux_train{N}_combo.png")
    plot_summary(S)
    rolling(S)
