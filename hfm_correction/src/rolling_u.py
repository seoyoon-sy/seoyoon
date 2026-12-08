"""열류계법(ISO 9869 평균법) U 의 시간 안정성: 보정 전후 비교.
U(t) = Σq / ΣΔT 를 (가) 측정 시작부터 누적, (나) 24시간 이동 창으로 계산.
경우:
  raw   : 측정 q, 측정 공기온도 차 (보정 없음)
  temp  : 측정 q, 보정한 온도 차. 실내외 환경온도 = (대류계수 × 공기 + 복사계수 × 복사온도) / 합 (오프셋·시간 이동 반영)
  stor  : temp 에 더해 모델이 계산한 벽 열 저장분을 측정 q 에서 뺌: q - (q_model - U_model ΔT_env)
변수 값은 results/explore/<변수>_best.csv 의 첫 3일로 고른 값 (λ 포함). 기본값(λ만)은 base.
안정성 지표 (첫 24시간 뒤부터): 24시간 이동 U 의 표준편차, 누적 U 가 최종값 ±5 % 안에 들어와 머무는 시각.
실행: python src/rolling_u.py 변수 [...]    결과: results/rolling_u/<변수>.csv, fig_<변수>.png"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
import make_voltra_delta as mv
import explore_params as ep

OUT = ep.OUT.parent / "rolling_u"; OUT.mkdir(parents=True, exist_ok=True); DAY = 1440


def series(u, p, lam):
    """보정 온도 차, 측정 q, 저장분 뺀 q, 모델 U."""
    Ti, To, qm, trs, te, mask = ep.data(u); n = len(Ti); L = ep.build(p, lam)
    Tis = ep.shift(Ti, p["shift_ti"]) + p["ti_off"]; Tos = To + p["to_off"]
    Tri = ep.shift(ep.lag(Tis, p["tr_lag"]), p["tr_shift"]) + p["tr_off"]
    b = w.simulate(L, Tis, Tos, hci=p["hci"], hco=p["hco"], eps_i=p["eps_i"], Tri=Tri)
    hri, hro = b["hri"], b["hro"]
    Tei = (p["hci"] * Tis + hri * Tri) / (p["hci"] + hri); Teo = Tos                      # 복도 쪽은 복사온도 = 공기온도
    q0, X, U = ep.sim(u, p, lam); q, _ = ep.fitw(q0, X, qm, trs[0])
    dT = Tei - Teo; qs = qm - (q - U * dT)
    return dT, qm, qs, U, mask


def roll(q, dT, ok):
    qq, dd = np.where(ok, q, 0.0), np.where(ok, dT, 0.0)
    cum = np.cumsum(qq) / np.where(np.cumsum(dd) == 0, np.nan, np.cumsum(dd))
    r24 = pd.Series(qq).rolling(DAY, min_periods=DAY // 2).sum().values / pd.Series(dd).rolling(DAY, min_periods=DAY // 2).sum().values
    return cum, r24


def stats(cum, r24, ok):
    k = np.arange(len(cum)) >= DAY; v = r24[k & ok & np.isfinite(r24)]; fin = cum[np.isfinite(cum)][-1]
    out = np.abs(cum / fin - 1) > 0.05; out[~np.isfinite(cum)] = True; last = np.where(out)[0]
    t5 = (last[-1] + 1) / DAY if len(last) else 0.0
    return dict(U_final=float(fin), r24_std=float(np.std(v)), r24_min=float(v.min()), r24_max=float(v.max()), conv5_day=float(t5))


def run(nm):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "WenQuanYi Zen Hei"; plt.rcParams["axes.unicode_minus"] = False
    B = pd.read_csv(ep.OUT / f"{nm}_best.csv"); rows = []
    fig, ax = plt.subplots(2, 3, figsize=(14, 7), sharex="col")
    for j, u in enumerate(ep.UNITS):
        b = B[B.unit.astype(str) == u].iloc[0]; base = pd.read_csv(ep.OUT / f"{nm}.csv")
        base = base[(base.unit.astype(str) == u) & np.isclose(base[nm], ep.DEF[nm]) & ((base.window == 0) if "window" in base else True)].iloc[0]
        d = mv.get(u, True)[0]; t = d.index
        cases = {}
        dT0, qm, qs0, U0, mask = series(u, ep.DEF, float(base.lam)); cases["보정 없음 (측정 q / 측정 ΔT)"] = (qm, dT0, "#191919")
        cases["λ만: 열 저장분 뺀 q"] = (qs0, dT0, "#888888")
        p = {**ep.DEF, nm: float(b[f"best_{nm}"])}; dT, qm, qs, U, mask = series(u, p, float(b.lam))
        if not np.allclose(dT, dT0): cases[f"{nm}={p[nm]:.3g}: 보정 ΔT"] = (qm, dT, "#00b894")
        cases[f"{nm}={p[nm]:.3g}: 보정 ΔT + 열 저장분 뺀 q"] = (qs, dT, "#257de0")
        for lab, (q, dt, c) in cases.items():
            cum, r24 = roll(q, dt, mask); s = stats(cum, r24, mask); rows.append(dict(unit=u, var=nm, value=p[nm], case=lab, **s))
            ax[0, j].plot(t, cum, color=c, lw=1.2, label=f"{lab}  ({s['U_final']:.3f}, ±5 % 수렴 {s['conv5_day']:.1f}일)")
            ax[1, j].plot(t, r24, color=c, lw=1.0, label=f"{lab}  (표준편차 {s['r24_std']:.3f})")
        ax[0, j].axhline(U, color="#257de0", lw=.8, ls=":"); ax[0, j].set_title(f"{u}호 누적 U (점선 = 보정 모델 U {U:.3f})", loc="left", fontsize=9.5)
        ax[1, j].set_title(f"{u}호 24시간 이동 U", loc="left", fontsize=9.5)
        for a in ax[:, j]:
            a.grid(alpha=.25); a.legend(frameon=False, fontsize=6.8, loc="upper right"); a.set_ylim(0.3, 1.3)
        ax[1, j].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%d"))
    ax[0, 0].set_ylabel("U, W/m²K"); ax[1, 0].set_ylabel("U, W/m²K")
    fig.suptitle(f"열류계법 U 의 안정성: {nm} 보정 전후 (값은 첫 3일로 고름)", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / f"fig_{nm}.png", dpi=130); plt.close(fig)
    R = pd.DataFrame(rows); R.to_csv(OUT / f"{nm}.csv", index=False); return R


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    for nm in sys.argv[1:]:
        print(run(nm).round(3).to_string(index=False), flush=True)
