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
UNITS = ["607", "606", "501"]; TRAIN_DAYS = 3; TEST0 = 6.0
LAMS = np.round(np.linspace(0.04, 0.16, 15), 4)
DEF = dict(eps_i=0.9, hci=1.7, hco=4.2, cap_in=1.0, cap_out=1.0, lamb_in=1.0, lag_q=0.0, shift_ti=0.0, tr_lag=0.0, tr_shift=0.0, tr_off=0.0, ti_off=0.0, to_off=0.0)
GRID = dict(eps_i=np.round(np.r_[0.05, np.arange(0.1, 1.001, 0.05)], 3), hci=np.round(np.geomspace(0.3, 12, 22), 3), hco=np.round(np.geomspace(0.5, 40, 22), 3),
            cap_in=np.round(np.geomspace(0.25, 4, 21), 3), cap_out=np.round(np.geomspace(0.25, 4, 21), 3),
            lamb_in=np.round(np.geomspace(0.3, 3, 21), 3), lag_q=np.array([0, 2, 5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 120, 150, 180.]),
            shift_ti=np.arange(-90, 91, 10.), tr_off=np.round(np.arange(-3, 3.01, 0.25), 2), ti_off=np.round(np.arange(-1.5, 1.51, 0.1), 2), to_off=np.round(np.arange(-1.5, 1.51, 0.1), 2), tr_shift=np.arange(-180, 181, 15.), tr_lag=np.array([0, 10, 20, 30, 45, 60, 90, 120, 180, 240, 300, 360, 480, 600, 720.]))
_D = {}


def data(u):
    if u not in _D:
        d, mask, _ = mv.get(u, True); n = len(d); day = np.arange(n) * mv.DT / 86400
        _D[u] = (cd.smooth(d.Ti.values), cd.smooth(d.To.values), d.q.values, mask & (day < TRAIN_DAYS), mask & (day >= TEST0), mask)
    return _D[u]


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
    """λ 하나: 학습 기간에서 모드를 맞춘 예측 q, 학습 SSE, U."""
    Ti, To, qm, tr, te, mask = data(u); n = len(Ti); z = np.zeros(n); L = build(p, lam); Tis = shift(Ti, p["shift_ti"]) + p["ti_off"]; To = To + p["to_off"]
    Tri = shift(lag(Tis, p["tr_lag"]), p["tr_shift"]) + p["tr_off"] if (p["tr_lag"] > 0 or p["tr_shift"] != 0 or p["tr_off"] != 0) else None
    b = w.simulate(L, Tis, To, hci=p["hci"], hco=p["hco"], eps_i=p["eps_i"], Tri=Tri); hi, ho = b["hi_tot"].mean(), b["ho_tot"].mean()
    tau, V = w.modes(L, hi, ho); hrb = b["hri"].mean() / p["eps_i"]
    M = [w.simulate(L, z, z, rad="linear", hrb=hrb, T_init=V[:, j], hci=p["hci"], hco=p["hco"], eps_i=p["eps_i"])["q_in"] for j in (0, 1)]
    q0 = lag(b["q_in"], p["lag_q"]); X = np.column_stack([lag(m, p["lag_q"]) for m in M])
    x = np.linalg.lstsq(X[tr], (qm - q0)[tr], rcond=None)[0]; q = q0 + X @ x
    return q, float(((q - qm)[tr] ** 2).sum()), w.u_value(L, hi, ho)


def task(a):
    u, p, lam = a; return sim(u, p, lam)[1]


def final(a):
    u, p, lam, edge = a; Ti, To, qm, tr, te, mask = data(u); q, sse, U = sim(u, p, lam); r = q - qm
    h = np.nanstd(pd.Series(np.where(te, r, np.nan)).rolling(60, center=True, min_periods=30).mean())
    return dict(unit=u, **{k: p[k] for k in p}, lam=lam, lam_edge=edge, U=U, train_rmse=float(np.sqrt(np.mean(r[tr] ** 2))),
                test_rmse=float(np.sqrt(np.mean(r[te] ** 2))), test_rmse_1h=float(h), test_bias=float(np.mean(r[te])))


def evaluate(pool, combos):
    """combos: [(u, p)] → 각 경우 λ 최적 후 결과."""
    sse = pool.map(task, [(u, p, l) for u, p in combos for l in LAMS], chunksize=4)
    fin = []
    for i, (u, p) in enumerate(combos):
        lam, _, edge = parabola(LAMS, np.array(sse[i * len(LAMS):(i + 1) * len(LAMS)])); fin.append((u, p, float(lam), bool(edge)))
    return pool.map(final, fin)


def plot(nm, T):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter, NullFormatter
    plt.rcParams["font.family"] = "WenQuanYi Zen Hei"; plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for a, u in zip(ax, ["607", "606", "501"]):
        g = T[T.unit.astype(str) == u].sort_values(nm); bt = g.loc[g.train_rmse.idxmin()]
        a.plot(g[nm], g.train_rmse, "o-", ms=3, color="#257de0", label="학습 3일 RMSE")
        a.plot(g[nm], g.test_rmse, "o-", ms=3, color="#f47230", label="검증 RMSE")
        a.axvline(DEF[nm], color="#666666", lw=.8, ls="--"); a.axvline(bt[nm], color="#257de0", lw=.8, ls=":")
        a.set_title(f"{u}호  (3일로 고른 값 {bt[nm]:.3g}: 검증 {bt.test_rmse:.3f}, 기본값 검증 "
                    f"{g.loc[np.isclose(g[nm], DEF[nm]), 'test_rmse'].iloc[0]:.3f})", loc="left", fontsize=9.5)
        if nm in ("hci", "hco", "cap_in", "cap_out", "lamb_in"):
            a.set_xscale("log"); a.xaxis.set_major_formatter(ScalarFormatter()); a.xaxis.set_minor_formatter(NullFormatter())
            a.set_xticks([x for x in (0.25, 0.5, 1, 2, 4, 8, 16, 32) if g[nm].min() * 0.99 <= x <= g[nm].max() * 1.01])
        a.set_xlabel(nm); a.grid(alpha=.25); a.legend(frameon=False, fontsize=8)
    ax[0].set_ylabel("RMSE, W/m²"); fig.suptitle(f"{nm}: 값마다 λ 를 다시 맞춤 (회색 점선 = 기본값, 파란 점선 = 3일로 고른 값)", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / f"fig_{nm}.png", dpi=130); plt.close(fig)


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
        with Pool(4) as pool:
            for u in UNITS:
                grids = [np.unique(np.r_[GRID[nm], DEF[nm]]) for nm in names]
                combos = [(u, {**DEF, **dict(zip(names, v))}) for v in itertools.product(*grids)]
                R = evaluate(pool, combos)
                if len(names) == 1:                                     # 학습 최소 주변 촘촘히
                    nm = names[0]; b = min(R, key=lambda r: r["train_rmse"])[nm]
                    extra = [v for v in refine(GRID[nm], b) if not np.isclose(GRID[nm], v).any()]
                    R += evaluate(pool, [(u, {**DEF, nm: float(v)}) for v in extra])
                rows += R; print(spec, u, "done", flush=True)
        T = pd.DataFrame(rows).sort_values(["unit"] + names); T.to_csv(OUT / f"{spec.replace(',', '_')}.csv", index=False)
        S = []
        for u, g in T.groupby("unit"):
            bt = g.loc[g.train_rmse.idxmin()]; bo = g.loc[g.test_rmse.idxmin()]
            base = g.loc[np.all([np.isclose(g[nm], DEF[nm]) for nm in names], axis=0)]
            S.append(dict(unit=u, spec=spec, **{f"best_{nm}": bt[nm] for nm in names}, lam=bt.lam, U=bt.U, train_rmse=bt.train_rmse,
                          test_rmse=bt.test_rmse, test_rmse_1h=bt.test_rmse_1h, test_bias=bt.test_bias,
                          base_test_rmse=float(base.test_rmse.iloc[0]) if len(base) else np.nan,
                          **{f"testbest_{nm}": bo[nm] for nm in names}, testbest_rmse=bo.test_rmse))
        S = pd.DataFrame(S); S.to_csv(OUT / f"{spec.replace(',', '_')}_best.csv", index=False)
        pd.set_option("display.width", 250); print(S.round(4).to_string(index=False), flush=True)
        if len(names) == 1:
            plot(names[0], T)
