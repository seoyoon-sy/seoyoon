"""물리 변수 탐색 (학습·검증 틀): 변수 하나(또는 둘)를 바꿔 가며 λ 와 함께 첫 3일 열류로 맞추고, 검증 기간(7일째~) 열류 오차를 봄.
변수 값 고르기는 학습 오차로만 (검증 오차는 보고용). λ 는 격자 15개 + 포물선, 고른 λ 에서 한 번 더 정확히 계산.
초기 상태 모드 2개는 학습 기간에서 함께 맞춤. 넓은 격자 → 학습 최소 주변을 촘촘히 한 번 더 (건너뛰기 확인).

변수 (기본값은 VOLTRA 와 같음):
  eps_i   실내 표면 방사율 (기본 0.9). 열류계 표면 방사율이 벽지와 다를 수 있음
  hci     실내 대류계수 W/m²K (기본 1.7). 실내 방사율 ε_i 와 효과가 같음 (둘 다 실내 표면 열전달계수)
  hco     실외(복도) 대류계수 (기본 4.2)
  cap_in  단열재 안쪽 층(실내측 벽돌 + 석고보드) 열용량 배수 (기본 1)
  cap_out 단열재 바깥쪽 층(시멘트 모르타르 + 벽돌) 열용량 배수 (기본 1)
  lamb_in 실내측 벽돌 열전도율 배수 (기본 1)
  lag_q   열류계 응답 지연: 모델 열류에 1차 지연 τ 분 (기본 0). 열류계 판과 접촉층의 열용량
  tr_lag  실내 복사온도 = 실내 공기온도의 1차 지연 τ 분 (기본 0 = 공기온도와 같음). 방의 다른 벽·가구 표면은 공기보다 늦게 데워짐
  ti_off  실내 온도 상수 오프셋 K (공기 + 복사, 센서 오차)
  to_off  실외(복도) 온도 상수 오프셋 K (공기 + 복사)
  tr_off  실내 복사온도만 상수 오프셋 K (실내 환경온도 = 공기·복사 가중 평균이 공기온도와 다름)
  tr_shift 실내 복사온도만 시간 이동 분 (- = 공기온도보다 앞섬, 바닥 난방 복사). 대류 쪽 공기온도는 그대로
  to_lag  복도 온도(공기 + 복사) 1차 지연 τ 분 (기본 0)
  tro_lag 복도 쪽 복사온도만 1차 지연 τ 분 (기본 0 = 공기온도와 같음). 복도의 다른 벽·바닥이 공기보다 늦게 데워짐
  ti_gain 실내 온도(공기 + 복사) 기울기: Ti + g (Ti - gain_ref). 센서 온도보다 벽 앞 온도가 더 크게 오르내림
  tr_gain 실내 복사온도만 기울기: Tr = Ti + g (Ti - gain_ref). 바닥 난방을 세게 틀어 방이 따뜻할수록 바닥 표면이 공기보다 훨씬 뜨거움
  tsi_bc  1 이면 실내 경계를 실측 표면온도 Tsi(30분 평균)로 둠 (실내 공기·복사·대류계수 불필요)
  shift_ti 실내 온도 시간 이동 분 (+ 면 측정 Ti 를 늦춤, 기본 0). 실내 온도 센서 위치·응답 차이
실행: python src/explore_params.py 변수[,변수2] [...]    결과: results/explore/<변수>.csv, fig_<변수>.png"""
import sys, itertools
from dataclasses import replace
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
import calibrate_delta as cd
import make_voltra_delta as mv
from calibrate_cap import parabola

OUT = Path(__file__).resolve().parents[1] / "results/explore"; OUT.mkdir(parents=True, exist_ok=True)
UNITS = ["607", "606", "501"]; TRAIN_DAYS = 3; TEST0 = 6.0; WIN = [0, 1, 2, 3]
LAMS = np.round(np.linspace(0.04, 0.16, 15), 4)
LAMS_WIDE = np.round(np.r_[np.linspace(0.04, 0.16, 15), np.linspace(0.18, 0.40, 12)], 4)   # 실내 방사율이 아주 낮을 때 (표면 열전달이 작아 λ 가 커짐)
DEF = dict(eps_i=0.9, hci=1.7, hco=4.2, cap_in=1.0, cap_out=1.0, lamb_in=1.0, lag_q=0.0, shift_ti=0.0, tr_lag=0.0, tr_shift=0.0, tr_off=0.0, ti_off=0.0, to_off=0.0, to_lag=0.0, tro_lag=0.0, ti_gain=0.0, tr_gain=0.0, gain_ref=0.0, tsi_bc=0.0)
GRID = dict(eps_i=np.round(np.r_[0.05, np.arange(0.1, 1.001, 0.05)], 3), hci=np.round(np.geomspace(0.3, 12, 22), 3), hco=np.round(np.geomspace(0.5, 40, 22), 3),
            cap_in=np.round(np.geomspace(0.25, 4, 21), 3), cap_out=np.round(np.geomspace(0.25, 4, 21), 3),
            lamb_in=np.round(np.geomspace(0.3, 3, 21), 3), lag_q=np.array([0, 2, 5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 120, 150, 180.]),
            shift_ti=np.arange(-90, 91, 10.), tr_off=np.round(np.arange(-3, 3.01, 0.25), 2), ti_off=np.round(np.arange(-1.5, 1.51, 0.1), 2), to_off=np.round(np.arange(-1.5, 1.51, 0.1), 2), tr_shift=np.arange(-180, 181, 15.), tr_lag=np.array([0, 10, 20, 30, 45, 60, 90, 120, 180, 240, 300, 360, 480, 600, 720.]))
GRID2 = dict(tr_shift=np.arange(-150, 1, 15.), hci=np.array([0.3, 0.5, 0.75, 1.0, 1.25, 1.7, 2.5, 3.5]))   # 두 변수 조합용 (덜 촘촘)
_D = {}


def data(u):
    """Ti, To, q, 학습 창 마스크들 (3일 창, 시작 0..3일), 검증 마스크."""
    if u not in _D:
        d, mask, _ = mv.get(u, True); n = len(d); day = np.arange(n) * mv.DT / 86400
        trs = [mask & (day >= s0) & (day < s0 + TRAIN_DAYS) for s0 in WIN]
        _D[u] = (cd.smooth(d.Ti.values), cd.smooth(d.To.values), d.q.values, trs, mask & (day >= TEST0), mask)
    return _D[u]


_TSI = {}


def tsi(u):
    if u not in _TSI: _TSI[u] = cd.smooth(mv.get(u, True)[0].Tsi.values)
    return _TSI[u]


def build(p, lam):
    L = []
    for k, x in enumerate(w.WALL_309):
        if x.name == w.INSULATION: x = replace(x, lam=lam)
        elif k > 2: x = replace(x, rho=x.rho * p["cap_in"], lam=x.lam * (p["lamb_in"] if x.name == "cement brick" else 1))
        else: x = replace(x, rho=x.rho * p["cap_out"])
        L.append(x)
    return L


def lag(x, tau):
    if tau <= 0: return x
    a = np.exp(-mv.DT / (tau * 60)); y = np.empty_like(x); y[0] = x[0]
    for k in range(1, len(x)): y[k] = a * y[k - 1] + (1 - a) * x[k]
    return y


def shift(x, m):
    s = int(round(m)); return x if s == 0 else (np.r_[np.full(s, x[0]), x[:-s]] if s > 0 else np.r_[x[-s:], np.full(-s, x[-1])])


def sim(u, p, lam):
    """λ 하나: 기본 열류 q0, 초기 모드 열류 X, U."""
    Ti, To, qm, trs, te, mask = data(u); n = len(Ti); z = np.zeros(n); L = build(p, lam)
    Tis = shift(Ti, p["shift_ti"]) + p["ti_off"] + p["ti_gain"] * (Ti - p["gain_ref"]); To = lag(To + p["to_off"], p["to_lag"])
    Tri = (shift(lag(Tis, p["tr_lag"]), p["tr_shift"]) + p["tr_off"] + p["tr_gain"] * (Tis - p["gain_ref"])
           if (p["tr_lag"] > 0 or p["tr_shift"] != 0 or p["tr_off"] != 0 or p["tr_gain"] != 0) else None)
    Tro = lag(To, p["tro_lag"]) if p["tro_lag"] > 0 else None
    if p.get("tro_damp", 0):                              # 복도 복사온도 = 복도 공기온도 변동을 줄인 값 (주변 벽은 덜 식음)
        Tro = To + p["tro_damp"] * (p["tro_ref"] - To)
    hci, eps_i = p["hci"], p["eps_i"]
    if p["tsi_bc"] > 0:                                   # 실내 경계 = 실측 표면온도 Tsi (대류계수를 아주 크게, 복사 없음)
        Tis, Tri, hci, eps_i = tsi(u), None, 1e4, 1e-6
    sp = int(p.get("spin", 0) * 1440)                     # 예열: 첫날 입력을 앞에 반복해 붙여 초기 상태를 만든다
    if sp:
        pre = lambda x: None if x is None else np.concatenate([np.tile(x[:1440], sp // 1440 + 1)[-sp:], x])
        b = w.simulate(L, pre(Tis), pre(To), hci=hci, hco=p["hco"], eps_i=eps_i, Tri=pre(Tri), Tro=pre(Tro))
        b = {k: (v[sp:] if isinstance(v, np.ndarray) and v.ndim == 1 and len(v) == n + sp else v) for k, v in b.items()}
    else:
        b = w.simulate(L, Tis, To, hci=hci, hco=p["hco"], eps_i=eps_i, Tri=Tri, Tro=Tro)
    hi, ho = b["hi_tot"].mean(), b["ho_tot"].mean()
    global LAST; LAST = b
    tau, V = w.modes(L, hi, ho); hrb = b["hri"].mean() / eps_i
    M = [w.simulate(L, z, z, rad="linear", hrb=hrb, T_init=V[:, j], hci=hci, hco=p["hco"], eps_i=eps_i)["q_in"] for j in (0, 1)]
    U = w.u_value(L, 6.65 if p["tsi_bc"] > 0 else hi, ho)       # Tsi 경계일 때 U 는 보통 실내 표면 열전달(1.7 + 복사 약 4.95)로
    return lag(b["q_in"], p["lag_q"]), np.column_stack([lag(m, p["lag_q"]) for m in M]), U


def fitw(q0, X, qm, tr):
    x = np.linalg.lstsq(X[tr], (qm - q0)[tr], rcond=None)[0]; q = q0 + X @ x; return q, float(((q - qm)[tr] ** 2).sum())


def task(a):
    u, p, lam = a; q0, X, _ = sim(u, p, lam); qm, trs = data(u)[2], data(u)[3]
    return [fitw(q0, X, qm, tr)[1] for tr in trs]


def final(a):
    u, p, lam, edge, wi = a; Ti, To, qm, trs, te, mask = data(u); tr = trs[wi]; q0, X, U = sim(u, p, lam); q, _ = fitw(q0, X, qm, tr); r = q - qm
    h = np.nanstd(pd.Series(np.where(te, r, np.nan)).rolling(60, center=True, min_periods=30).mean())
    return dict(unit=u, window=WIN[wi], **{k: p[k] for k in p}, lam=lam, lam_edge=edge, U=U, train_rmse=float(np.sqrt(np.mean(r[tr] ** 2))),
                test_rmse=float(np.sqrt(np.mean(r[te] ** 2))), test_rmse_1h=float(h), test_bias=float(np.mean(r[te])))


def evaluate(pool, combos):
    """combos: [(u, p)] → 각 경우, 학습 창마다 λ 최적 후 결과."""
    sse = pool.map(task, [(u, p, l) for u, p in combos for l in LAMS], chunksize=4)
    fin = []
    for i, (u, p) in enumerate(combos):
        S = np.array(sse[i * len(LAMS):(i + 1) * len(LAMS)])
        for wi in range(len(WIN)):
            lam, _, edge = parabola(LAMS, S[:, wi]); fin.append((u, p, float(lam), bool(edge), wi))
    return pool.map(final, fin, chunksize=2)


def plot(nm, T):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter, NullFormatter
    plt.rcParams["font.family"] = "WenQuanYi Zen Hei"; plt.rcParams["axes.unicode_minus"] = False
    if "window" not in T: T = T.assign(window=0)
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.2), sharex="col")
    WC = ["#257de0", "#00b894", "#6a4ce2", "#f2a600"]
    for j, u in enumerate(["607", "606", "501"]):
        G = T[T.unit.astype(str) == u]; g = G[G.window == 0].sort_values(nm); bt = g.loc[g.train_rmse.idxmin()]; a = ax[0, j]
        a.plot(g[nm], g.train_rmse, "o-", ms=3, color="#257de0", label="학습 RMSE (12/21~23)")
        a.plot(g[nm], g.test_rmse, "o-", ms=3, color="#f47230", label="검증 RMSE (12/27~)")
        a.axvline(DEF[nm], color="#666666", lw=.8, ls="--"); a.axvline(bt[nm], color="#257de0", lw=.8, ls=":")
        a.set_title(f"{u}호  (3일로 고른 값 {bt[nm]:.3g}: 검증 {bt.test_rmse:.3f}, 기본값 검증 "
                    f"{g.loc[np.isclose(g[nm], DEF[nm]), 'test_rmse'].iloc[0]:.3f})", loc="left", fontsize=9.5)
        a.grid(alpha=.25); a.legend(frameon=False, fontsize=8)
        b = ax[1, j]; us, ub = [], []
        for wi, (wv, gw) in enumerate(G.groupby("window")):
            gw = gw.sort_values(nm); k = gw.train_rmse.idxmin(); c = WC[wi % 4]
            b.plot(gw[nm], gw.U, "-", lw=1, color=c, label=f"학습 창 {int(wv)}일째부터 3일")
            b.plot([gw.loc[k, nm]], [gw.loc[k, "U"]], "o", ms=6, color=c, mec="white", mew=1.5, zorder=3)
            us.append(gw.loc[k, "U"]); ub.append(gw.loc[np.isclose(gw[nm], DEF[nm]), "U"].iloc[0])
        b.axvline(DEF[nm], color="#666666", lw=.8, ls="--")
        b.set_title(f"U, 창마다 고른 값(점): {min(us):.3f}~{max(us):.3f}  (기본값: {min(ub):.3f}~{max(ub):.3f})", loc="left", fontsize=9.5)
        b.set_xlabel(nm); b.grid(alpha=.25)
        if j == 0: b.legend(frameon=False, fontsize=7.5)
        for a in (ax[0, j], b):
            if nm in ("hci", "hco", "cap_in", "cap_out", "lamb_in"):
                a.set_xscale("log"); a.xaxis.set_major_formatter(ScalarFormatter()); a.xaxis.set_minor_formatter(NullFormatter())
                a.set_xticks([x for x in (0.25, 0.5, 1, 2, 4, 8, 16, 32) if g[nm].min() * 0.99 <= x <= g[nm].max() * 1.01])
    ax[0, 0].set_ylabel("RMSE, W/m²"); ax[1, 0].set_ylabel("U, W/m²K")
    fig.suptitle(f"{nm}: 값마다 λ 를 다시 맞춤 (회색 점선 = 기본값, 파란 점선 = 첫 3일로 고른 값)", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / f"fig_{nm}.png", dpi=130); plt.close(fig)


def plot2(names, T):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "WenQuanYi Zen Hei"; plt.rcParams["axes.unicode_minus"] = False
    a1, a2 = names; fig, ax = plt.subplots(2, 3, figsize=(14, 7.5))
    for j, u in enumerate(["607", "606", "501"]):
        g = T[(T.unit.astype(str) == u) & (T.window == 0)]; bt = g.loc[g.train_rmse.idxmin()]; bo = g.loc[g.test_rmse.idxmin()]
        base = g.loc[np.isclose(g[a1], DEF[a1]) & np.isclose(g[a2], DEF[a2])].iloc[0]
        for i, (col, ttl) in enumerate([("train_rmse", "학습 RMSE (12/21~23)"), ("test_rmse", "검증 RMSE (12/27~)")]):
            P = g.pivot_table(index=a2, columns=a1, values=col); a = ax[i, j]
            m = a.pcolormesh(P.columns, np.arange(len(P.index)), P.values, cmap="Blues_r", shading="nearest")
            a.set_yticks(np.arange(len(P.index))); a.set_yticklabels([f"{v:g}" for v in P.index]); fig.colorbar(m, ax=a, fraction=.046)
            yi = lambda v: list(P.index).index(v)
            a.plot(bt[a1], yi(bt[a2]), "o", ms=9, mfc="none", mec="#f47230", mew=2, label=f"3일로 고른 값 (검증 {bt.test_rmse:.3f})")
            a.plot(bo[a1], yi(bo[a2]), "x", ms=9, color="#191919", mew=2, label=f"검증 최선 ({bo.test_rmse:.3f})")
            a.plot(DEF[a1], yi(DEF[a2]), "s", ms=7, mfc="none", mec="#666666", mew=1.5, label=f"기본값 (검증 {base.test_rmse:.3f})")
            a.set_title(f"{u}호 {ttl}", loc="left", fontsize=9.5); a.set_xlabel(a1); a.set_ylabel(a2)
            if i == 0: a.legend(frameon=True, fontsize=7, loc="lower left")
    fig.suptitle(f"{a1} + {a2} 함께 맞춤 (값마다 λ 다시 맞춤)", fontsize=11); fig.tight_layout()
    fig.savefig(OUT / f"fig_{a1}_{a2}.png", dpi=130); plt.close(fig)


def refine(vals, best):
    v = np.sort(np.unique(vals)); k = int(np.searchsorted(v, best)); lo, hi = v[max(k - 1, 0)], v[min(k + 1, len(v) - 1)]
    return np.linspace(lo, hi, 9)


if __name__ == "__main__":
    if sys.argv[1] == "plot":
        for nm in sys.argv[2:]:
            plot(nm, pd.read_csv(OUT / f"{nm}.csv"))
        sys.exit()
    for spec in sys.argv[1:]:
        names = spec.split(","); rows = []
        LAMS = LAMS_WIDE if "eps_i" in names else np.round(np.linspace(0.04, 0.16, 15), 4)
        with Pool(4) as pool:
            for u in UNITS:
                grids = [np.unique(np.r_[(GRID2 if len(names) > 1 and nm in GRID2 else GRID)[nm], DEF[nm]]) for nm in names]
                combos = [(u, {**DEF, **dict(zip(names, v))}) for v in itertools.product(*grids)]
                R = evaluate(pool, combos)
                if len(names) == 1:                                     # 학습 최소 주변 촘촘히
                    nm = names[0]; b = min([r for r in R if r["window"] == 0], key=lambda r: r["train_rmse"])[nm]
                    extra = [v for v in refine(GRID[nm], b) if not np.isclose(GRID[nm], v).any()]
                    R += evaluate(pool, [(u, {**DEF, nm: float(v)}) for v in extra])
                rows += R; print(spec, u, "done", flush=True)
        T = pd.DataFrame(rows).sort_values(["unit"] + names); T.to_csv(OUT / f"{spec.replace(',', '_')}.csv", index=False)
        S = []
        for u, G in T.groupby("unit"):
            g = G[G.window == 0]; bt = g.loc[g.train_rmse.idxmin()]; bo = g.loc[g.test_rmse.idxmin()]
            isb = lambda x: np.all([np.isclose(x[nm], DEF[nm]) for nm in names], axis=0); base = g.loc[isb(g)]
            sel = G.loc[G.groupby("window").train_rmse.idxmin()]; bw = G.loc[isb(G)]
            S.append(dict(unit=u, spec=spec, **{f"best_{nm}": bt[nm] for nm in names}, lam=bt.lam, U=bt.U, train_rmse=bt.train_rmse,
                          test_rmse=bt.test_rmse, test_rmse_1h=bt.test_rmse_1h, test_bias=bt.test_bias,
                          base_test_rmse=float(base.test_rmse.iloc[0]) if len(base) else np.nan,
                          **{f"testbest_{nm}": bo[nm] for nm in names}, testbest_rmse=bo.test_rmse,
                          U_win_min=sel.U.min(), U_win_max=sel.U.max(), test_win_mean=sel.test_rmse.mean(),
                          baseU_win_min=bw.U.min(), baseU_win_max=bw.U.max(), base_test_win_mean=bw.test_rmse.mean()))
        S = pd.DataFrame(S); S.to_csv(OUT / f"{spec.replace(',', '_')}_best.csv", index=False)
        pd.set_option("display.width", 250); print(S.round(4).to_string(index=False), flush=True)
        if len(names) == 1:
            plot(names[0], T)
        else:
            plot2(names, T)
