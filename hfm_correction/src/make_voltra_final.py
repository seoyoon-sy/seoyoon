"""최종 추천 경우의 VOLTRA 파일: 첫 3일(12/21~12/23) 열류로만 정한 값 (results/final/summary.csv, train_days=3).
  hfm      : 열류계법 U 로 역산한 λ, 보정 없음 (비교 기준)
  lam      : λ 만 보정
  tr_shift : λ + 실내 복사온도 시간 이동. 복사온도 파일 TR_<세대>.fte 를 따로 넣음 (interior trfu=T03)
  shift_ti : λ + 실내 온도 시간 이동 (공기 + 복사 함께, TI 파일 자체를 이동)
  cap_in   : λ + 단열재 안쪽 층(실내측 벽돌 + 석고보드) 열용량 배수. 실내측 벽돌을 새 재료(colr=7)로 나누고 밀도를 곱함
  tr_cap   : tr_shift + cap_in 함께
입력 온도: Ti, To 튀는 값 보정 + 30분 평균. 검증 기간은 8일째(12/28 00:00 무렵)부터 끝까지.
실행: python src/make_voltra_final.py    결과: data/voltra/final_<세대>_<경우>/, data/voltra/voltra_final_files.zip"""
import sys, math, shutil, zipfile
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
import calibrate_delta as cd
import make_voltra_delta as mv
import explore_params as ep
import final_compare as fc

VDIR = mv.VDIR; TEST0 = 7.0; CASES = ["hfm", "lam", "tr_shift", "cap_in", "tr_cap"]
DESC = {"hfm": "열류계법 U = Σq/Σ(Ti-To) (첫 3일) 가 나오도록 역산한 λ, 보정 없음 (비교 기준)", "lam": "λ 만 보정", "tr_shift": "λ + 실내 복사온도 시간 이동 (복사온도 파일 따로)",
        "shift_ti": "λ + 실내 온도 시간 이동 (공기 + 복사 함께)", "cap_in": "λ + 단열재 안쪽 층(실내측 벽돌 + 석고보드) 열용량 배수",
        "tr_cap": "λ + 실내 복사온도 시간 이동 + 안쪽 층 열용량 배수"}


def post_vtr(path, unit, tr=False, cap=None):
    L = path.read_bytes().decode("latin-1").split("\r\n")
    if tr:                                                        # 실내 복사온도를 T03 함수로
        zone = None
        for i, x in enumerate(L):
            if x.startswith("name="): zone = x[5:]
            if x == "trfu=T02" and zone == "interior": L[i] = "trfu=T03"
        k = max(i for i, x in enumerate(L) if x.startswith("funp="))
        L[k + 1:k + 1] = ["funt=6 0", "funr=T03", f"funn=TR_{unit}.fte", "funp= 0 0 0 0 0 0"]
    if cap is not None and not np.isclose(cap, 1.0):
        h = next(i for i, x in enumerate(L) if x == "colr=6" and L[i + 1].startswith("crgb="))
        L[h + 3:h + 3] = ["colr=7", "crgb=96 32 32", "type=0"]                     # 새 재료 색 (실내측 벽돌)
        m = next(i for i, x in enumerate(L) if x == "colr=6" and L[i + 1] == "name=cement brick")
        blk = L[m:m + 9]; assert blk[5].startswith("ro  =")
        new = ["colr=7", "name=cement brick inner"] + blk[2:5] + [f"ro  ={1700 * cap:.3f}"] + blk[6:]
        g = next(i for i, x in enumerate(L) if x == "name=gypsum board"); gr = next(i for i in range(g, g + 8) if L[i].startswith("ro  ="))
        L[gr] = f"ro  ={700 * cap:.3f}"
        L[m + 9:m + 9] = new
        b = next(i for i, x in enumerate(L) if x.startswith("blok=1 6 ")); assert L[b].split()[4:6] == ["25", "30"]
        L[b] = L[b].replace("blok=1 6 ", "blok=1 7 ")
    path.write_bytes("\r\n".join(L).encode("latin-1"))


if __name__ == "__main__":
    S = pd.read_csv(mv.ROOT / "results/final/summary.csv", dtype={"unit": str}); S = S[S.train_days == 3]
    rows, folders = [], []
    for u in ep.UNITS:
        d, mask, _ = mv.get(u, True); qm = d.q.values; n = len(qm); t = d.index; day = np.arange(n) * mv.DT / 86400
        train = mask & (day < 3); test = mask & (day >= TEST0); comp = mask & (day >= 1)
        Ti, To = cd.smooth(d.Ti.values), cd.smooth(d.To.values); days = math.ceil(n * mv.DT / 86400); t0 = t[0].strftime("%Y-%m-%d %H:%M:%S")
        for c in CASES:
            r = S[(S.unit == u) & (S.case == c)].iloc[0]; lam = float(r.lam); v = float(r.value)
            p = fc.params(c, r); v2 = float(r.value2) if c == "tr_cap" else np.nan
            TI = ep.shift(Ti, p["shift_ti"]); TR = ep.shift(TI, p["tr_shift"]) if c in ("tr_shift", "tr_cap") else None
            L = ep.build(p, lam); b = w.simulate(L, TI, To, hci=mv.HCI, hco=mv.HCO, Tri=TR)
            U = w.u_value(L, b["hi_tot"].mean(), b["ho_tot"].mean())
            ra = w.simulate(L, TI, To, hci=mv.HCI, hco=mv.HCO, Tri=TR, cells=w.VOLTRA_CELLS)
            o = VDIR / f"final_{u}_{c}"; o.mkdir(parents=True, exist_ok=True); folders.append(o)
            mv.write_bc(o / f"TI_{u}.fte", "fte", TI, f"{u} indoor temp = Ti(30min mean) shifted {p['shift_ti']:+g} min, start {t0}, 1 min", n, days)
            mv.write_bc(o / f"TO_{u}.fte", "fte", To, f"{u} corridor temp = To(30min mean), start {t0}, 1 min", n, days)
            if TR is not None:
                mv.write_bc(o / f"TR_{u}.fte", "fte", TR, f"{u} indoor radiant temp = Ti(30min mean) shifted {v:+g} min, start {t0}, 1 min", n, days)
            mv.write_bc(o / f"HI_{u}.fht", "fht", np.full(n, mv.HCI), f"interior convective coefficient {mv.HCI}", n, days)
            mv.write_bc(o / f"HO_{u}.fht", "fht", np.full(n, mv.HCO), f"exterior convective coefficient {mv.HCO}", n, days)
            vtr = o / f"wall_{u}_{c}.vtr"; mv.write_vtr(vtr, u, lam, n); post_vtr(vtr, u, tr=TR is not None, cap=p["cap_in"])
            for f in ("ID.fsd", "IG.fsg"):
                shutil.copy(VDIR / f, o / f)
            q = ra["q_in"]; e = lambda m: float(np.sqrt(np.mean((q - qm)[m] ** 2)))
            pd.DataFrame({"t": t, "time_s": np.arange(n) * mv.DT, "train": train.astype(int), "test": test.astype(int), "compare": comp.astype(int),
                          "ti_filled": d.ti_filled.values.astype(int), "Ti_meas": d.Ti.values, "To_meas": d.To.values, "TI_input": TI, "TO_input": To,
                          "TR_input": TI if TR is None else TR, "q_meas": qm, "q_in_voltragrid": q, "Tsi_voltragrid": ra["Tsi"], "Tso_voltragrid": ra["Tso"]}
                         ).to_csv(o / "expected_wall1d.csv", index=False, float_format="%.5f")
            s = dict(unit=u, case=c, value=v if c != "lam" else np.nan, value2=v2, lam=lam, U=U, rmse_train=e(train & comp), rmse_test=e(test),
                     bias_test=float(np.mean((q - qm)[test])))
            rows.append(s)
            extra = {"hfm": "", "lam": "", "tr_shift": f"  TR_{u}.fte : 실내 복사온도 = 실내 온도를 {v:+g}분 이동 (- = 앞당김: 지금 복사온도 = {-v:g}분 뒤 공기온도)\n"
                                             f"               .vtr 의 interior 구역 trfu=T03, 함수 funt=6 (funr=T03, funn=TR_{u}.fte) 추가\n",
                     "shift_ti": f"  TI 파일 자체를 {v:+g}분 이동 (공기 + 복사 함께, 복사온도는 trfu=T02 그대로)\n",
                     "cap_in": f"  실내측 벽돌(blok=1, y 25~30)을 새 재료 colr=7 'cement brick inner' 로 나눔: 밀도 1700 × {v:g} = {1700 * v:.1f}\n"
                               f"  석고보드 밀도 700 × {v:g} = {700 * v:.1f}  (열전도율은 그대로)\n",
                     "tr_cap": f"  TR_{u}.fte : 실내 복사온도 = 실내 온도를 {v:+g}분 이동, interior trfu=T03 (funt=6 추가)\n"
                               f"  실내측 벽돌을 새 재료 colr=7 로 나눔: 밀도 1700 × {v2:g} = {1700 * v2:.1f}, 석고보드 밀도 700 × {v2:g} = {700 * v2:.1f}\n"}[c]
            (o / "README.txt").write_text(f"""{u}호 VOLTRA 최종 비교 파일: {DESC[c]}

값은 첫 3일(12/21 00:00 ~ 12/24 00:00, train=1) 열류로만 정함. 검증 기간은 8일째(12/28 00:00 무렵)부터 끝까지 (test=1).
기간: {t0} 부터 {n}분 (calc={(n - 1) * mv.DT} 초), 1분 간격
  TI_{u}.fte : 실내 온도 = 측정 Ti(튀는 값 보정, 30분 평균){f" 를 {p['shift_ti']:+g}분 이동" if c == "shift_ti" else ""}
  TO_{u}.fte : 복도 온도 = 측정 To(튀는 값 보정, 30분 평균)
  HI / HO    : 대류계수 {mv.HCI} / {mv.HCO} W/m²K (고정), 일사 없음
{extra}벽: wall_{u}_{c}.vtr, 단열재 λ = {lam:.6f} W/mK  ->  U = {U:.3f} W/m²K
{"실내 온도 빈 구간 (ti_filled=1): 모델 역산 값. 비교에서는 뺌." + chr(10) if d.ti_filled.any() else ""}초기 상태: 첫 시각 경계조건의 정상상태. 첫 24시간은 비교에서 뺌 (compare=0).
1차원 모델 기대 RMSE (W/m²): 학습 (첫 24시간 제외) {s['rmse_train']:.3f}, 검증 {s['rmse_test']:.3f}, 검증 평균 차이 {s['bias_test']:+.3f}
expected_wall1d.csv 의 q_in_voltragrid 가 VOLTRA 실내 표면 열류 기대값, q_meas 가 실측 (튀는 값 보정).
""", encoding="utf-8")
        print(u, "done", flush=True)
    R = pd.DataFrame(rows); R.to_csv(mv.ROOT / "results/voltra_final_summary.csv", index=False)
    with zipfile.ZipFile(VDIR / "voltra_final_files.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for o in folders:
            for f in sorted(o.iterdir()):
                z.write(f, f"{o.name}/{f.name}")
    pd.set_option("display.width", 200); print(R.round(4).to_string(index=False))
