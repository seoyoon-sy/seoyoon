"""온도 최적화(실내 시계열 보정 + 실내외 상수 보정) 결과로 VOLTRA 검증 파일 만들기. 세대마다 전체 측정 기간, 1분 간격.

VOLTRA 경계조건에서는 복사온도가 공기온도를 따라간다 (trfu=T01/T02). 그래서 여기서는 보정을 모두 "공기 + 복사 함께" 로 다시 맞춘다:
  실내 입력 TI = Ti(30분 평균) + c_i + δ(t)     실외 입력 TO = To(30분 평균) + c_o
  (복사온도를 따로 재지 않았으므로, 공기 센서가 틀리면 복사온도로 가정한 값도 같이 틀린다 -> 이렇게 보는 것이 일관됨)
설정: δ 매듭 1시간, α 3, 평균 0, c_i·c_o ±0.3 K, 대류계수 1.7 / 4.2 고정, λ 격자 + 포물선.
초기 상태: VOLTRA 는 첫 시각 경계조건의 정상상태에서 시작하므로, 기대값도 같은 방식(모드 보정 없음)으로 계산한다.
  -> 첫 24시간은 초기 상태 영향이 남으므로 비교에서 뺀다 (compare 열).
출력: data/voltra/opt_<세대>/ (TI_<세대>.fte, TO_<세대>.fte, HI_<세대>.fht, HO_<세대>.fht, wall_<세대>_opt.vtr, ID.fsd, IG.fsg,
      expected_wall1d.csv, README.txt), results/voltra_opt_summary.csv
실행: python src/make_voltra_delta.py [세대 ...]"""
import sys, math, shutil
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
import calibrate_full as cf
import calibrate_delta as cd
from calibrate_cap import layers, parabola
from calibrate_delta_out import solve

ROOT = Path(__file__).resolve().parents[1]; VDIR = ROOT / "data/voltra"; SRC_VTR = VDIR / "wall_mesh.vtr"
KNOT, ALPHA, DT, HCI, HCO = 1, 3.0, 60, 1.7, 4.2
# 세대별 기간: (계산 시작, 맞춤·비교 시작). 없으면 측정 시작부터 계산하고 맞춤은 전체, 비교는 24시간 뒤부터.
# 606: Ti 가 12/21 13.9 °C 에서 12/29 까지 하루 0.3~0.4 K 씩 계속 올라 12/30 부터 19.5~19.8 °C 로 수렴.
#      -> 12/29 00:00 부터 계산(하루는 초기 상태 영향을 빼는 예열), 12/30 00:00 부터 맞춤과 비교.
PERIOD = {"606": ("2022-12-29 00:00", "2022-12-30 00:00")}


FILL = ROOT / "results/fill_ti"     # 실내 온도 빈 구간: 벽 모델 역산 값 (src/fill_ti.py). 맞춤과 비교에서는 계속 뺀다.


def get(unit, full=False):
    """계산 기간의 자료, 맞춤 마스크, 비교 마스크. full=True 면 측정 전체."""
    d, mask = cf.data(unit)
    f = FILL / f"{unit}_gap_inverse.csv"
    if f.exists() and d.ti_filled.any():
        g = pd.read_csv(f, parse_dates=["t"]); g = g[g.filled == 1]
        d = d.copy(); k = d.ti_filled.values; assert k.sum() == len(g)
        d.loc[k, "Ti"] = g.Ti_model_inverse.values
    if unit in PERIOD and not full:
        a, b = PERIOD[unit]; k = d.index >= a; d, mask = d[k], mask[k]
        fit = mask & (d.index >= b); return d, fit, fit.copy()
    return d, mask, mask & (np.arange(len(d)) >= 1440)


def responses(args):
    """λ 하나: q0, 실내·실외 상수 +1 K (공기 + 복사), 모드 2개, 실내 계단 응답."""
    unit, lam, full = args if len(args) == 3 else (*args, False)
    d, _, _ = get(unit, full); Ti, To = cd.smooth(d.Ti.values), cd.smooth(d.To.values); n = len(Ti); z = np.zeros(n)
    L = layers(1.0, lam); b = w.simulate(L, Ti, To); q0 = b["q_in"]
    phi_i = w.simulate(L, Ti + 1, To)["q_in"] - q0
    phi_o = w.simulate(L, Ti, To + 1)["q_in"] - q0
    hi, ho = b["hi_tot"].mean(), b["ho_tot"].mean(); tau, V = w.modes(L, hi, ho); hrb = b["hri"].mean() / 0.9
    M = [w.simulate(L, z, z, rad="linear", hrb=hrb, T_init=V[:, j])["q_in"] for j in (0, 1)]
    step = np.ones(n); step[0] = 0.0
    g = w.simulate(L, step, z, rad="linear", hrb=hrb, T_init=np.zeros(len(V)))["q_in"]
    return unit, lam, np.vstack([q0, phi_i, phi_o, M[0], M[1]]), g, w.u_value(L, hi, ho)


GAP_PEN, AFTER_PEN, AFTER_MIN = 1e-4, 0.1, 24 * 60   # 빈 구간 매듭 벌점 배율, 빈 구간 뒤 하루 매듭 벌점 배율


def solve_w(X, y, mask, B, alpha, pen, zm, cfix=None):
    """cd.solve 와 같되 매듭마다 벌점 배율 pen, 평균 0 조건은 zm 인 매듭만."""
    K = B.shape[1]; m = mask.sum(); p = X.shape[1]
    A = X[mask] / np.sqrt(m); r = y[mask] / np.sqrt(m); G = A.T @ A; h = A.T @ r
    G[4:, 4:] += np.diag(pen * alpha / K)
    wgt = np.where(zm, B[mask].mean(0), 0.0); cv = np.zeros(p); cv[4:] = wgt / wgt.sum() * 1e3; G += np.outer(cv, cv)
    cases = [cfix] if cfix is not None else [(fi, fo) for fi in (None, -cd.SPEC, cd.SPEC) for fo in (None, -cd.SPEC, cd.SPEC)]
    best, bx = np.inf, None
    for fi, fo in cases:
        fixed = {j: v for j, v in ((0, fi), (1, fo)) if v is not None}; fr = [j for j in range(p) if j not in fixed]
        x = np.zeros(p)
        for j, v in fixed.items(): x[j] = v
        hf = h[fr] - (G[np.ix_(fr, list(fixed))] @ np.array(list(fixed.values())) if fixed else 0)
        x[fr] = np.linalg.solve(G[np.ix_(fr, fr)], hf)
        if abs(x[0]) > cd.SPEC + 1e-9 or abs(x[1]) > cd.SPEC + 1e-9: continue
        obj = x @ G @ x - 2 * h @ x
        if obj < best: best, bx = obj, x
    return bx


def fit_at(R, g, qm, mask, B, cfix=None, gap=None):
    X = cd.design(R, g, B)
    if gap is not None and gap.any():
        # 실내 온도 빈 구간: 그 구간 q 도 맞춤에 넣고, 그 구간 δ 는 벌점 거의 없이 (모델 역산과 같음), 평균 0 조건에서 뺀다.
        # 빈 구간 뒤 하루는 벽이 빈 구간 온도를 기억하므로 δ 벌점을 줄여 함께 맞춘다.
        i = np.where(gap)[0]; after = np.zeros_like(gap); after[i[-1] + 1:i[-1] + 1 + AFTER_MIN] = True
        free = B[gap].sum(0) > 0; semi = (B[after].sum(0) > 0) & ~free
        pen = np.where(free, GAP_PEN, np.where(semi, AFTER_PEN, 1.0))
        fm = mask | (gap & (np.arange(len(qm)) >= cf.SKIP))
        x = solve_w(X, qm - R[0], fm, B, ALPHA, pen, ~free, cfix)
    else:
        x = cd.solve(X, qm - R[0], mask, B, ALPHA) if cfix is None else solve(X, qm - R[0], mask, [(4, B, ALPHA)], cfix=cfix)
    return x, R[0] + X @ x


def full_offsets(unit, res):
    """센서 상수 오차는 측정 내내 같다고 보고 측정 전체에서 정한다 (짧은 기간에서는 U 와 맞바뀌어 정해지지 않음)."""
    d, mask, _ = get(unit, True); qm = d.q.values; B = cd.basis(len(qm), KNOT * 60)
    rs = sorted([r for r in res if r[0] == unit], key=lambda r: r[1])
    rm = np.array([np.sqrt(np.mean((fit_at(R, g, qm, mask, B)[1] - qm)[mask] ** 2)) for _, _, R, g, _ in rs])
    lam, _, _ = parabola(cd.LAMS, rm); _, _, R, g, _ = responses((unit, lam, True)); x, _ = fit_at(R, g, qm, mask, B)
    return float(x[0]), float(x[1])


def write_bc(path, tag, values, com, n, days):
    lo, hi = math.floor(np.min(values)) - 1, math.ceil(np.max(values)) + 1
    lines = [f"COM {com}", f"TIM 0 {DT} {n - 1}", f"FMT 7 1 1 {lo} {hi}", "DAT 1 37.4 126.97 0",
             f"NFT 86400 2 0.333 100 20 0 {days} 0 1"] + [f"{tag}\t{v:.3f}" for v in values]
    path.write_bytes("\r\n".join(lines).encode("ascii"))


def write_vtr(path, unit, lam, n):
    lines = SRC_VTR.read_bytes().decode("latin-1").split("\r\n"); out, zone, nlam = [], None, 0
    rep = {"TO_3.fte": f"TO_{unit}.fte", "TI_3.fte": f"TI_{unit}.fte", "HO_2.fht": f"HO_{unit}.fht", "HI_2.fht": f"HI_{unit}.fht"}
    for L in lines:
        k = L.split("=")[0]; v = L.split("=", 1)[1] if "=" in L else ""
        if k == "name": zone = v
        if k == "lamb":
            nlam += 1
            if nlam == 4: L = f"lamb={lam:.6f}"                       # 단열재 (네 번째 재료)
        elif k == "calc": L = f"calc={(n - 1) * DT}"
        elif k == "save": L = "save=0 1"
        elif k == "solz" and zone == "exterior_zone1": L = "solz=0"
        elif k == "funn" and v in rep: L = "funn=" + rep[v]
        out.append(L)
    assert nlam >= 4
    path.write_bytes("\r\n".join(out).encode("latin-1"))


def make(unit, res, cfix=None):
    d, mask, comp = get(unit); qm = d.q.values; n = len(qm); t = d.index
    dts = np.diff(t.values).astype("timedelta64[ms]").astype(float) / 1000      # 기록기 시각이 몇 초 밀린 곳이 있음 (606·607 각 1곳)
    assert ((dts > 30) & (dts < 120)).all(), "1분 간격에서 크게 벗어난 곳이 있음"     # 모델과 VOLTRA 모두 한 줄 = 1분으로 본다
    B = cd.basis(n, KNOT * 60)
    rs = sorted([r for r in res if r[0] == unit], key=lambda r: r[1])
    gap = d.ti_filled.values
    rm = np.array([np.sqrt(np.mean((fit_at(R, g, qm, mask, B, cfix, gap)[1] - qm)[mask] ** 2)) for _, _, R, g, _ in rs])
    lam, _, edge = parabola(cd.LAMS, rm)
    _, _, R, g, U = responses((unit, lam)); x, qfit = fit_at(R, g, qm, mask, B, cfix, gap); delta = B @ x[4:]
    Ti, To = cd.smooth(d.Ti.values), cd.smooth(d.To.values); TI = Ti + x[0] + delta; TO = To + x[1]
    L = layers(1.0, lam)
    ra = w.simulate(L, TI, TO, hci=HCI, hco=HCO, cells=w.VOLTRA_CELLS)
    rb = w.simulate(L, TI, TO, hci=HCI, hco=HCO, dx_max=0.005)
    raw = w.simulate(L, d.Ti.values, d.To.values, hci=HCI, hco=HCO, cells=w.VOLTRA_CELLS)     # 보정 전 (측정 원본 입력)
    e = lambda q: float(np.sqrt(np.mean((q - qm)[comp] ** 2)))
    eh = lambda q: float(np.nanstd(pd.Series(np.where(comp, q - qm, np.nan)).rolling(60, center=True, min_periods=30).mean()))

    o = VDIR / f"opt_{unit}"; o.mkdir(parents=True, exist_ok=True); days = math.ceil(n * DT / 86400); t0 = t[0].strftime("%Y-%m-%d %H:%M:%S")
    write_bc(o / f"TI_{unit}.fte", "fte", TI, f"{unit} indoor effective temp = Ti(30min mean) + c_i {x[0]:+.3f} + delta(t), start {t0}, 1 min", n, days)
    write_bc(o / f"TO_{unit}.fte", "fte", TO, f"{unit} corridor temp = To(30min mean) + c_o {x[1]:+.3f}, start {t0}, 1 min", n, days)
    write_bc(o / f"HI_{unit}.fht", "fht", np.full(n, HCI), f"interior convective coefficient {HCI}", n, days)
    write_bc(o / f"HO_{unit}.fht", "fht", np.full(n, HCO), f"exterior convective coefficient {HCO}", n, days)
    write_vtr(o / f"wall_{unit}_opt.vtr", unit, lam, n)
    for f in ("ID.fsd", "IG.fsg"):
        shutil.copy(VDIR / f, o / f)
    pd.DataFrame({"t": t, "time_s": np.arange(n) * DT, "compare": comp.astype(int), "ti_filled": d.ti_filled.values.astype(int),
                  "Ti_meas": d.Ti.values, "To_meas": d.To.values, "TI_input": TI, "TO_input": TO, "delta": delta,
                  "q_meas": qm, "Tsi_meas": d.Tsi.values,
                  "q_in_voltragrid": ra["q_in"], "Tsi_voltragrid": ra["Tsi"], "Tso_voltragrid": ra["Tso"],
                  "q_in_5mm": rb["q_in"], "Tsi_5mm": rb["Tsi"], "q_in_raw_input": raw["q_in"]}
                 ).to_csv(o / "expected_wall1d.csv", index=False, float_format="%.5f")
    s = dict(unit=unit, lam=lam, lam_edge=edge, U=U, c_i=x[0], c_o=x[1], delta_std=float(delta[mask].std()),
             delta_min=float(delta[mask].min()), delta_max=float(delta[mask].max()), n=n, days=days,
             rmse_raw=e(raw["q_in"]), rmse_opt=e(ra["q_in"]), rmse_opt_5mm=e(rb["q_in"]), rmse_fit=e(qfit),
             rmse1h_raw=eh(raw["q_in"]), rmse1h_opt=eh(ra["q_in"]), grid_vs_5mm=float(np.sqrt(np.mean((ra["q_in"] - rb["q_in"]) ** 2))))
    (o / "README.txt").write_text(f"""{unit}호 VOLTRA 검증 파일 (온도 최적화 결과)

기간: {t0} 부터 {n}분 (calc={(n - 1) * DT} 초), 1분 간격
경계조건
  TI_{unit}.fte : 실내 유효온도 = 측정 Ti(30분 평균) {x[0]:+.3f} K + δ(t)   (δ: 1시간 매듭, 평균 0, 표준편차 {s['delta_std']:.3f} K)
  TO_{unit}.fte : 복도(실외) 온도 = 측정 To(30분 평균) {x[1]:+.3f} K
  HI_{unit}.fht : 실내 대류계수 {HCI} W/m²K (고정)
  HO_{unit}.fht : 실외 대류계수 {HCO} W/m²K (고정)
  복사온도는 공기온도를 따라감 (원본 .vtr 의 trfu=T01/T02 그대로). 일사 없음 (solz=0).
벽: wall_{unit}_opt.vtr, 단열재(네 번째 재료) λ = {lam:.6f} W/mK  ->  U = {U:.3f} W/m²K
{"실내 온도 빈 구간 (ti_filled=1, " + t[d.ti_filled.values][0].strftime("%m/%d %H:%M") + " ~ " + t[d.ti_filled.values][-1].strftime("%m/%d %H:%M") + "): 기준선은 벽 모델 역산 값 (src/fill_ti.py, 가림 검증 오차 약 0.1 K). 그 위의 δ 는 이 구간 실측 q 로 벌점 없이, 구간 뒤 하루는 벌점을 줄여 함께 맞춤. 비교에서는 뺌." + chr(10) if d.ti_filled.any() else ""}초기 상태: 첫 시각 경계조건의 정상상태 (VOLTRA 기본과 같음). 비교 시작: {t[comp][0]:%Y-%m-%d %H:%M} (그 전은 초기 상태 영향이 남는 예열 구간).
맞춤에 쓴 구간: {"λ 와 δ 는 비교 구간, 상수 보정은 측정 전체 (센서 오차는 측정 내내 같다고 봄)" if unit in PERIOD else "계산 기간 전체 (첫 3시간 제외)"}

expected_wall1d.csv (1차원 모델 기대값)
  compare=1 인 행만 비교 (예열 구간, 열류 이상값, Ti 채운 구간 제외)
  q_in_voltragrid : VOLTRA 와 같은 격자로 푼 실내 표면 열류 (W/m², 실내 -> 벽 양수)
  q_in_5mm        : 5 mm 격자
  q_in_raw_input  : 보정 전 측정 Ti, To 를 그대로 넣은 값 (비교용)
  q_meas, Tsi_meas: 실측

RMSE (compare=1, W/m²): 보정 전 {s['rmse_raw']:.3f} -> 보정 후 {s['rmse_opt']:.3f}  (1시간 평균 오차 {s['rmse1h_raw']:.3f} -> {s['rmse1h_opt']:.3f})
VOLTRA 결과의 실내 표면 열류가 q_in_voltragrid 와 같으면 1차원 모델과 VOLTRA 가 같은 답을 낸다는 뜻이다.
""", encoding="utf-8")
    print(" ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in s.items()), flush=True)
    return s


if __name__ == "__main__":
    units = sys.argv[1:] or ["606", "607", "501"]
    with Pool(4) as p:
        res = p.map(responses, [(u, l) for u in units for l in cd.LAMS])
        resf = p.map(responses, [(u, l, True) for u in units if u in PERIOD for l in cd.LAMS])
    S = pd.DataFrame([make(u, res, full_offsets(u, resf) if u in PERIOD else None) for u in units]); f = ROOT / "results/voltra_opt_summary.csv"
    if f.exists():
        old = pd.read_csv(f, dtype={"unit": str}); S = pd.concat([old[~old.unit.isin(units)], S]).set_index("unit").loc[[u for u in ["606", "607", "501"] if u in set(old.unit) | set(units)]].reset_index()
    S.to_csv(f, index=False)
    pd.set_option("display.width", 250); print(S.round(4).to_string(index=False))
