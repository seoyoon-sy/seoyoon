"""학습·검증 VOLTRA 파일: 첫 3일(12/21~12/23) 열류로만 상수를 정하고 측정 전체를 계산.
경우 3가지 (값은 results/train_test/windows.csv 의 N=3, start=0 줄):
  hfmU : 열류계법 U = Σq/Σ(Ti-To) 가 나오도록 역산한 λ, 오프셋 0
  lam  : 열류에 맞춰 보정한 λ, 오프셋 0
  off  : 열류에 맞춰 보정한 λ + 실내·실외 오프셋 (공기 + 복사)
입력 온도: Ti, To 튀는 값 보정 + 30분 평균. 501 실내 온도 빈 구간은 모델 역산 값 (비교 제외).
실행: python src/make_voltra_train3.py    결과: data/voltra/train3_<세대>_<경우>/, data/voltra/voltra_train3_files.zip"""
import sys, math, shutil, zipfile
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
import calibrate_delta as cd
import make_voltra_delta as mv
import train_test as tt
from calibrate_cap import layers

VDIR = mv.VDIR; CASES = {"hfmU": "avg_sim", "lam": "lam", "off": "off"}
DESC = {"hfmU": "열류계법 U 로 역산한 λ, 오프셋 없음", "lam": "열류에 맞춰 보정한 λ, 오프셋 없음", "off": "열류에 맞춰 보정한 λ + 실내·실외 상수 오프셋"}

if __name__ == "__main__":
    W = pd.read_csv(tt.OUT / "windows.csv"); W = W[(W.N.astype(str) == "3") & (W.start == 0)]
    rows, folders = [], []
    for u in tt.UNITS:
        d, mask, _ = mv.get(u, True); qm = d.q.values; n = len(qm); t = d.index; day = np.arange(n) * mv.DT / 86400
        train = mask & (day < 3); test = mask & (day >= tt.TEST0); comp = mask & (day >= 1)
        Ti, To = cd.smooth(d.Ti.values), cd.smooth(d.To.values); days = math.ceil(n * mv.DT / 86400); t0 = t[0].strftime("%Y-%m-%d %H:%M:%S")
        for tag, kind in CASES.items():
            r = W[(W.unit == int(u)) & (W.kind == kind)].iloc[0]; lam, ci, co = float(r.lam), float(r.c_i), float(r.c_o)
            TI, TO = Ti + ci, To + co; L = layers(1.0, lam); U = w.u_value(L, *[x.mean() for x in (lambda b: (b["hi_tot"], b["ho_tot"]))(
                w.simulate(L, TI, TO, hci=mv.HCI, hco=mv.HCO))])
            ra = w.simulate(L, TI, TO, hci=mv.HCI, hco=mv.HCO, cells=w.VOLTRA_CELLS)
            o = VDIR / f"train3_{u}_{tag}"; o.mkdir(parents=True, exist_ok=True); folders.append(o)
            mv.write_bc(o / f"TI_{u}.fte", "fte", TI, f"{u} indoor temp = Ti(30min mean) + offset {ci:+.3f}, start {t0}, 1 min", n, days)
            mv.write_bc(o / f"TO_{u}.fte", "fte", TO, f"{u} corridor temp = To(30min mean) + offset {co:+.3f}, start {t0}, 1 min", n, days)
            mv.write_bc(o / f"HI_{u}.fht", "fht", np.full(n, mv.HCI), f"interior convective coefficient {mv.HCI}", n, days)
            mv.write_bc(o / f"HO_{u}.fht", "fht", np.full(n, mv.HCO), f"exterior convective coefficient {mv.HCO}", n, days)
            mv.write_vtr(o / f"wall_{u}_{tag}.vtr", u, lam, n)
            for f in ("ID.fsd", "IG.fsg"):
                shutil.copy(VDIR / f, o / f)
            q = ra["q_in"]; e = lambda m: float(np.sqrt(np.mean((q - qm)[m] ** 2)))
            pd.DataFrame({"t": t, "time_s": np.arange(n) * mv.DT, "train": train.astype(int), "test": test.astype(int), "compare": comp.astype(int),
                          "ti_filled": d.ti_filled.values.astype(int), "Ti_meas": d.Ti.values, "To_meas": d.To.values, "TI_input": TI, "TO_input": TO,
                          "q_meas": qm, "q_in_voltragrid": q, "Tsi_voltragrid": ra["Tsi"], "Tso_voltragrid": ra["Tso"]}
                         ).to_csv(o / "expected_wall1d.csv", index=False, float_format="%.5f")
            s = dict(unit=u, case=tag, lam=lam, U=U, c_i=ci, c_o=co, rmse_train=e(train & comp), rmse_test=e(test), bias_test=float(np.mean((q - qm)[test])))
            if tag == "hfmU": s["U_hfm"] = float(qm[train].sum() / (Ti - To)[train].sum())
            rows.append(s)
            (o / "README.txt").write_text(f"""{u}호 VOLTRA 학습·검증 파일: {DESC[tag]}

상수는 첫 3일(12/21 00:00 ~ 12/24 00:00, train=1) 열류로만 정함. 검증 기간은 12/27 00:00 부터 끝까지 (test=1).
기간: {t0} 부터 {n}분 (calc={(n - 1) * mv.DT} 초), 1분 간격
  TI_{u}.fte : 실내 온도 = 측정 Ti(튀는 값 보정, 30분 평균) {ci:+.3f} K
  TO_{u}.fte : 복도 온도 = 측정 To(튀는 값 보정, 30분 평균) {co:+.3f} K
  HI / HO    : 대류계수 {mv.HCI} / {mv.HCO} W/m²K (고정), 복사온도는 공기온도를 따라감, 일사 없음
벽: wall_{u}_{tag}.vtr, 단열재 λ = {lam:.6f} W/mK  ->  U = {U:.3f} W/m²K
{f"열류계법 U (첫 3일, Σq/Σ(Ti-To)) = {s['U_hfm']:.3f}, 이 값이 나오도록 λ 를 역산" + chr(10) if tag == "hfmU" else ""}{"실내 온도 빈 구간 (ti_filled=1): 모델 역산 값. 비교에서는 뺌." + chr(10) if d.ti_filled.any() else ""}초기 상태: 첫 시각 경계조건의 정상상태. 첫 24시간은 비교에서 뺌 (compare=0).
1차원 모델 기대 RMSE (W/m²): 학습 (첫 24시간 제외) {s['rmse_train']:.3f}, 검증 {s['rmse_test']:.3f}, 검증 평균 차이 {s['bias_test']:+.3f}
expected_wall1d.csv 의 q_in_voltragrid 가 VOLTRA 실내 표면 열류 기대값, q_meas 가 실측 (튀는 값 보정).
""", encoding="utf-8")
        print(u, "done", flush=True)
    S = pd.DataFrame(rows); S.to_csv(mv.ROOT / "results/voltra_train3_summary.csv", index=False)
    with zipfile.ZipFile(VDIR / "voltra_train3_files.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for o in folders:
            for f in sorted(o.iterdir()):
                z.write(f, f"{o.name}/{f.name}")
    pd.set_option("display.width", 200); print(S.round(4).to_string(index=False))
