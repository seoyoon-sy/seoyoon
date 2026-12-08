"""비교용: 상수 오프셋만 쓴 VOLTRA 검증 파일 (시계열 보정 δ(t) 없음).
입력: Ti, To 튀는 값 보정 + 30분 평균, 실내·실외 상수 오프셋(±0.3 K, 공기 + 복사 함께), 대류계수 1.7 / 4.2 고정, λ 격자 + 포물선.
초기 상태 영향은 첫 24시간 비교 제외. 501 의 실내 온도 빈 구간은 모델 역산 값 (맞춤·비교 제외).
실행: python src/make_voltra_offset.py [세대 ...]   결과: data/voltra/offset_<세대>/, results/voltra_offset_summary.csv"""
import sys, math, shutil
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
import calibrate_delta as cd
import make_voltra_delta as mv
from calibrate_delta_out import solve
from calibrate_cap import layers, parabola

ROOT = mv.ROOT; VDIR = mv.VDIR


def fit(R, qm, mask):
    X = np.column_stack([R[1], R[2], R[3], R[4]]); x = solve(X, qm - R[0], mask, [])
    return x, R[0] + X @ x


def make(u, res):
    d, mask, comp = mv.get(u, True); qm = d.q.values; n = len(qm); t = d.index
    rs = sorted([r for r in res if r[0] == u], key=lambda r: r[1])
    rm = np.array([np.sqrt(np.mean((fit(R, qm, mask)[1] - qm)[mask] ** 2)) for _, _, R, _, _ in rs])
    lam, _, edge = parabola(cd.LAMS, rm); _, _, R, _, U = mv.responses((u, lam, True)); x, qfit = fit(R, qm, mask)
    Ti, To = cd.smooth(d.Ti.values), cd.smooth(d.To.values); TI, TO = Ti + x[0], To + x[1]; L = layers(1.0, lam)
    ra = w.simulate(L, TI, TO, hci=mv.HCI, hco=mv.HCO, cells=w.VOLTRA_CELLS)
    raw = w.simulate(L, d.Ti.values, d.To.values, hci=mv.HCI, hco=mv.HCO, cells=w.VOLTRA_CELLS)
    comp = mask & (np.arange(n) >= 1440)
    e = lambda q: float(np.sqrt(np.mean((q - qm)[comp] ** 2)))
    eh = lambda q: float(np.nanstd(pd.Series(np.where(comp, q - qm, np.nan)).rolling(60, center=True, min_periods=30).mean()))
    o = VDIR / f"offset_{u}"; o.mkdir(parents=True, exist_ok=True); days = math.ceil(n * mv.DT / 86400); t0 = t[0].strftime("%Y-%m-%d %H:%M:%S")
    mv.write_bc(o / f"TI_{u}.fte", "fte", TI, f"{u} indoor temp = Ti(30min mean) + offset {x[0]:+.3f}, start {t0}, 1 min", n, days)
    mv.write_bc(o / f"TO_{u}.fte", "fte", TO, f"{u} corridor temp = To(30min mean) + offset {x[1]:+.3f}, start {t0}, 1 min", n, days)
    mv.write_bc(o / f"HI_{u}.fht", "fht", np.full(n, mv.HCI), f"interior convective coefficient {mv.HCI}", n, days)
    mv.write_bc(o / f"HO_{u}.fht", "fht", np.full(n, mv.HCO), f"exterior convective coefficient {mv.HCO}", n, days)
    mv.write_vtr(o / f"wall_{u}_offset.vtr", u, lam, n)
    for f in ("ID.fsd", "IG.fsg"):
        shutil.copy(VDIR / f, o / f)
    pd.DataFrame({"t": t, "time_s": np.arange(n) * mv.DT, "compare": comp.astype(int), "ti_filled": d.ti_filled.values.astype(int),
                  "Ti_meas": d.Ti.values, "To_meas": d.To.values, "TI_input": TI, "TO_input": TO, "q_meas": qm, "Tsi_meas": d.Tsi.values,
                  "q_in_voltragrid": ra["q_in"], "Tsi_voltragrid": ra["Tsi"], "Tso_voltragrid": ra["Tso"], "q_in_raw_input": raw["q_in"]}
                 ).to_csv(o / "expected_wall1d.csv", index=False, float_format="%.5f")
    s = dict(unit=u, lam=lam, lam_edge=edge, U=U, c_i=x[0], c_o=x[1], rmse_raw=e(raw["q_in"]), rmse_offset=e(ra["q_in"]),
             rmse1h_raw=eh(raw["q_in"]), rmse1h_offset=eh(ra["q_in"]), bias_offset=float(np.mean((ra["q_in"] - qm)[comp])))
    (o / "README.txt").write_text(f"""{u}호 VOLTRA 비교용 파일: 상수 오프셋만 (시계열 보정 δ(t) 없음)

기간: {t0} 부터 {n}분 (calc={(n - 1) * mv.DT} 초), 1분 간격
  TI_{u}.fte : 실내 온도 = 측정 Ti(튀는 값 보정, 30분 평균) {x[0]:+.3f} K
  TO_{u}.fte : 복도 온도 = 측정 To(튀는 값 보정, 30분 평균) {x[1]:+.3f} K
  HI / HO    : 대류계수 {mv.HCI} / {mv.HCO} W/m²K (고정), 복사온도는 공기온도를 따라감, 일사 없음
벽: wall_{u}_offset.vtr, 단열재 λ = {lam:.6f} W/mK  ->  U = {U:.3f} W/m²K
{"실내 온도 빈 구간 (ti_filled=1): 모델 역산 값 + 오프셋. 맞춤과 비교에서는 뺌." + chr(10) if d.ti_filled.any() else ""}초기 상태: 첫 시각 경계조건의 정상상태. 첫 24시간은 비교에서 뺌 (compare=0).
RMSE (compare=1, W/m²): 보정 전 {s['rmse_raw']:.3f} -> 오프셋 {s['rmse_offset']:.3f}  (1시간 평균 오차 {s['rmse1h_raw']:.3f} -> {s['rmse1h_offset']:.3f})
expected_wall1d.csv 의 q_in_voltragrid 가 VOLTRA 실내 표면 열류 기대값, q_meas 가 실측 (튀는 값 보정).
""", encoding="utf-8")
    return s


if __name__ == "__main__":
    units = sys.argv[1:] or ["607", "501"]
    with Pool(4) as p:
        res = p.map(mv.responses, [(u, l, True) for u in units for l in cd.LAMS])
    S = pd.DataFrame([make(u, res) for u in units]); S.to_csv(ROOT / "results/voltra_offset_summary.csv", index=False)
    pd.set_option("display.width", 200); print(S.round(4).to_string(index=False))
