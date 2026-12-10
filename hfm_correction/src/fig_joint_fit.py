"""호실별 동시 맞춤 결과 그림: 호실마다 열류(위)와 실내 표면온도(아래), 실측 vs 보정 없음 / λ + 복사온도 이동 (hci 1.7) /
공통 hci 2.5 / 호실별 동시 맞춤. 오른쪽 = 날짜별 평균 차 (모델 - 실측). 학습 3일·7일 각각 그림 하나."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from multiprocessing import Pool
import explore_params as ep, final_compare as fc, tro_damp as td, bc_sweep_fine as bf, tsi_check as tc, joint_fit as jf
OUT = fc.OUT; JF = pd.read_csv(OUT / "joint_fit.csv", dtype={"unit": str}); H = pd.read_csv(OUT / "tsi_hci.csv", dtype={"unit": str})
F = tc.F; UN = ["607", "606", "501"]


def cases(u, N):
    s = lambda c: td.S0[(td.S0.unit == u) & (td.S0.train_days == N) & (td.S0.case == c)].iloc[0]; base = bf.base(u, N)
    g0 = F[(F.unit == u) & (F.train_days == N) & (F["var"] == "ti_off") & np.isclose(F.value, 0)].iloc[0]
    h = H[(H.unit == u) & (H.N == N) & np.isclose(H.hci, 2.5)].iloc[0]; x = JF[(JF.unit == u) & (JF.N == N)].iloc[0]
    xs = dict(hci=float(x.hci), tr_shift=float(x.tr_shift), c=float(x.c), ti_off=float(x.ti_off), to_off=float(x.to_off), tr_off=float(x.tr_off))
    nm = f"호실별 동시 맞춤 (hci {x.hci:g}, 복사 {x.tr_off:+g} K, 이동 {x.tr_shift:g}분" + (f", 복도 완화 {x.c:g}" if x.c else "") + (f", 실내 {x.ti_off:+g} K" if x.ti_off else "") + ")"
    return [(u, N, "hfm", "보정 없음 (U 역산)", {**ep.DEF}, float(s("hfm").lam)),
            (u, N, "tr_shift", "λ + 복사온도 이동 (hci 1.7)", base, float(g0.lam)),
            (u, N, "hci25", "λ + 복사온도 이동, hci 2.5 (공통)", {**base, "hci": 2.5}, float(h.lam)),
            (u, N, "joint", nm, jf.P(u, N, xs), float(x.lam))]


def job(a):
    u, N, k, nm, p, lam = a; q, T, U = tc.sim_tsi(u, p, lam, bf.NS.index(N)); return u, N, k, nm, U, q, T


if __name__ == "__main__":
    matplotlib, plt = fc._plt(); fc.prep()
    NS = [N for N in bf.NS if set(UN) <= set(JF[JF.N == N].unit)]     # 세 호실이 다 끝난 학습일만 (계산 중에도 그릴 수 있게)
    with Pool(4) as pool: R = pool.map(job, [c for N in NS for u in UN for c in cases(u, N)])
    COL = {"hfm": fc.COL["hfm"], "tr_shift": fc.COL["tr_shift"], "hci25": "#6a4ce2", "joint": "#257de0"}; rows = []
    for N in NS:
        fig, ax = plt.subplots(6, 2, figsize=(20, 25), gridspec_kw=dict(width_ratios=[2.4, 1]))
        for i, u in enumerate(UN):
            d = ep.mv.get(u, True)[0]; qm, m = ep.data(u)[2], ep.data(u)[5]; Tm = ep.tsi(u); n = len(qm); day = np.arange(n) / 1440
            ok = m & np.isfinite(Tm) & (day >= 180 / 1440); g30 = np.arange(n) // 30; idx = d.index[::30][:g30.max() + 1]
            m30 = lambda y: pd.Series(np.where(ok, y, np.nan)).groupby(g30).mean().values[:len(idx)]
            for r, (meas, unit_, lab) in enumerate([(qm, "W/m²", "열류"), (Tm, "K", "실내 표면온도")]):
                a, b = ax[2 * i + r, 0], ax[2 * i + r, 1]; M = m30(meas); a.plot(idx, M, c="#191919", lw=1.9, label="실측", zorder=5)
                for j, (uu, NN, k, nm, U, q, T) in enumerate([x for x in R if x[0] == u and x[1] == N]):
                    y = q if r == 0 else T; e = y - meas; w = ok & (day >= N)
                    rm = float(np.sqrt(np.mean(e[w] ** 2))); rows.append(dict(unit=u, N=N, case=k, what=lab, U=U, after=rm, bias=float(np.mean(e[w]))))
                    a.plot(idx, m30(y), c=COL[k], lw=1.2, label=f"{nm}  검증 {rm:.3f} {unit_}" + (f", U {U:.3f}" if r == 0 else ""))
                    dd = pd.Series(m30(y) - M, index=idx).resample("1D").mean()
                    b.bar(np.arange(len(dd)) + (j - 1.5) * .2, dd.values, .19, color=COL[k])
                for c in (a, b): c.grid(alpha=.25); [c.spines[s].set_visible(False) for s in ("top", "right")]
                a.axvspan(d.index[0], d.index[0] + pd.Timedelta(days=N), color="#257de0", alpha=.08, lw=0)
                b.axvspan(-.5, N - .5, color="#257de0", alpha=.08, lw=0); b.axhline(0, c="k", lw=.7)
                b.set_xticks(np.arange(len(dd))); b.set_xticklabels([f"{t:%d}" for t in dd.index], fontsize=8)
                a.set_title(f"{u}호 · {lab} (30분 평균, 파란 칸 = 학습 {N}일)", loc="left", fontsize=11); a.set_ylabel(f"{lab}, " + ("W/m²" if r == 0 else "°C"))
                b.set_title(f"{u}호 · 날짜별 평균 차 (모델 - 실측), {unit_}", loc="left", fontsize=10); a.legend(frameon=False, fontsize=8.2, loc="upper right" if r == 0 else "lower right")
                a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d"))
                if r == 0: lo, hi = np.nanmin(M[6:]), np.nanmax(M[6:]); a.set_ylim(lo - 1.5, hi + 1.0)
                else: b.set_ylim(-1.0, 0.6)
        fig.suptitle(f"학습 {N}일: 호실마다 경계조건을 따로 골라 열류와 표면온도를 함께 맞춘 결과 (검증 = 학습 뒤 날짜의 RMSE)", fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 1 - 0.5 / fig.get_figheight()]); fig.savefig(OUT / f"fig_joint_fit_{N}d.png", dpi=105)
    T_ = pd.DataFrame(rows); T_.to_csv(OUT / "joint_fit_compare.csv", index=False); pd.set_option("display.width", 250)
    print(T_.pivot_table(index=["unit", "N", "case"], columns="what", values=["after", "bias"]).round(3).to_string()); print(T_[T_.what == "열류"][["unit", "N", "case", "U"]].round(3).to_string(index=False))
