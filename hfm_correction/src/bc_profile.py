"""501호: 경계조건 보정 변수를 어디에 두든 U 가 정해지지 않는지 확인 (열용량 보정 전 점검).
변수 하나를 고정값으로 바꿔 가며, 그때마다 λ 와 초기 모드 2개를 최적으로 맞춘 7일 q RMSE 와 U 를 기록한다(프로파일).
  ti_off : 실내 온도(공기 + 복사)에 더하는 오프셋 (K)   - 기존 offset_profile 과 같음
  to_off : 실외(복도) 온도(공기 + 복사)에 더하는 오프셋 (K)
  hci    : 실내 대류계수 (W/m2K, 기본 1.7)
  hco    : 실외 대류계수 (W/m2K, 기본 4.2)
U 는 그 경계조건에서의 공기 대 공기 U (대류계수를 바꾸면 표면 열저항도 바뀐다).
실행: python src/bc_profile.py    결과: results/bc_profile/"""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.optimize import lsq_linear
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
from field_data import load

OUT = Path(__file__).resolve().parents[1] / "results/bc_profile"; OUT.mkdir(parents=True, exist_ok=True)
UNIT = "501"
LAMS = np.linspace(0.03, 0.16, 40)
OFFS = np.round(np.arange(-2.0, 2.01, 0.1), 2)
HCI = [0.5, 0.8, 1.0, 1.3, 1.7, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0]
HCO = [1.0, 1.5, 2.0, 3.0, 4.2, 6.0, 8.0, 12.0, 20.0]
DEFAULT = dict(ti_off=0.0, to_off=0.0, hci=1.7, hco=4.2)

d = load(f"{UNIT}호", "2022-12-21", 7)
Ti, To, qm = d.Ti.values, d.To.values, d.q.values; n = len(Ti)
MASK = (np.arange(n) >= 180) & ~d.ti_filled.values


def fit(L, hci, hco, q0, b):
    """초기 모드 2개만 선형으로 맞춘 RMSE 를 돌려주는 함수(추가 기저 x 를 받아서)."""
    hi, ho = b["hi_tot"].mean(), b["ho_tot"].mean()
    tau, V = w.modes(L, hi, ho); z = np.zeros(n); hrb = b["hri"].mean() / 0.9
    ph = [w.simulate(L, z, z, hci=hci, hco=hco, rad="linear", hrb=hrb, T_init=V[:, j])["q_in"] for j in (0, 1)]
    A = np.column_stack([p[MASK] for p in ph])
    def rmse(extra):
        y = (qm - q0 - extra)[MASK]; s = lsq_linear(A, y)
        return np.sqrt(np.mean((A @ s.x - y) ** 2))
    return rmse, w.u_value(L, hi, ho)


def task(lam):
    L = w.with_lambda(w.WALL_309, lam)
    rows = []
    b = w.simulate(L, Ti, To); q0 = b["q_in"]
    phi_i = w.simulate(L, Ti + 1.0, To)["q_in"] - q0
    phi_o = w.simulate(L, Ti, To + 1.0)["q_in"] - q0
    rmse, U = fit(L, 1.7, 4.2, q0, b)
    for v in OFFS:
        rows.append(dict(var="ti_off", value=v, lam=lam, U=U, rmse=rmse(v * phi_i)))
        rows.append(dict(var="to_off", value=v, lam=lam, U=U, rmse=rmse(v * phi_o)))
    for name, vals in (("hci", HCI), ("hco", HCO)):
        for v in vals:
            kw = dict(hci=v, hco=4.2) if name == "hci" else dict(hci=1.7, hco=v)
            bb = w.simulate(L, Ti, To, **kw)
            r, Uh = fit(L, kw["hci"], kw["hco"], bb["q_in"], bb)
            rows.append(dict(var=name, value=v, lam=lam, U=Uh, rmse=r(0.0)))
    return rows


if __name__ == "__main__":
    if "--plot" in sys.argv:                      # 계산은 건너뛰고 grid.csv 로 다시 그림
        R = pd.read_csv(OUT / "grid.csv")
    else:
        with Pool(4) as p:
            R = pd.DataFrame([r for rows in p.map(task, LAMS) for r in rows])
        R.to_csv(OUT / "grid.csv", index=False)
    rows = []
    for (v, val), g in R.groupby(["var", "value"]):    # λ 격자 최소 근처 포물선 보간, U 는 λ 에 대해 선형 보간
        g = g.sort_values("lam"); x, y, u = g.lam.values, g.rmse.values, g.U.values
        i = int(np.argmin(y)); edge = i in (0, len(x) - 1)
        if edge:
            lam, r = x[i], y[i]
        else:
            c = np.polyfit(x[i - 1:i + 2], y[i - 1:i + 2], 2)
            lam = float(np.clip(-c[1] / (2 * c[0]), x[i - 1], x[i + 1])) if c[0] > 0 else x[i]; r = np.polyval(c, lam)
        rows.append(dict(var=v, value=val, lam=lam, U=np.interp(lam, x, u), rmse=r, lam_at_edge=edge))
    prof = pd.DataFrame(rows).sort_values(["var", "value"]).reset_index(drop=True)
    prof.to_csv(OUT / "profile.csv", index=False)
    pd.set_option("display.width", 200)
    for v, g in prof.groupby("var", sort=False):
        print(f"\n[{v}]"); print(g.drop(columns="var").to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    VARS = [("ti_off", "indoor temp. offset, K"), ("to_off", "outdoor (corridor) temp. offset, K"),
            ("hci", "indoor convective coeff., W/(m²K)"), ("hco", "outdoor convective coeff., W/(m²K)")]
    base = prof[(prof["var"] == "ti_off") & np.isclose(prof.value, 0)].iloc[0]
    fig, axs = plt.subplots(2, 4, figsize=(15, 6.5), sharey="row")
    for k, (v, lab) in enumerate(VARS):
        g = prof[prof["var"] == v]
        axs[0, k].plot(g.value, g.rmse, "o-", ms=3, color="#1f77b4")
        axs[1, k].plot(g.value, g.U, "o-", ms=3, color="#d62728")
        e = g[g.lam_at_edge]
        axs[1, k].plot(e.value, e.U, "x", color="k", ms=7, label="λ at grid edge" if len(e) else None)
        for ax in axs[:, k]:
            ax.axvline(DEFAULT[v], color="#888888", ls="--", lw=1); ax.grid(alpha=.3)
        if v.endswith("off"):
            for ax in axs[:, k]: ax.axvspan(-0.3, 0.3, color="#dddddd", lw=0)
        else:
            for ax in axs[:, k]:
                ax.set_xscale("log"); vals = HCI if v == "hci" else HCO
                ax.set_xticks(vals); ax.set_xticklabels([f"{x:g}" for x in vals], fontsize=8); ax.minorticks_off()
        axs[1, k].set_xlabel(lab)
        if len(e): axs[1, k].legend(frameon=False)
    axs[0, 0].set_ylabel("best 7-day q RMSE, W/m²"); axs[1, 0].set_ylabel("U at best fit, W/(m²K)")
    axs[0, 0].set_ylim(prof.rmse.min() * 0.97, base.rmse * 1.37)
    fig.suptitle(f"{UNIT}: one boundary variable fixed at a time, λ and initial state refitted "
                 f"(dashed = default, grey = ±0.3 K sensor spec)")
    fig.tight_layout(); fig.savefig(OUT / "fig_bc_profile_501.png", dpi=150)
