"""중첩 격자 N0 ~ N2 VOLTRA 정상상태(t=0) 결과와 hbcalc 2D, 3D(버리기 1e-4, 없음) 비교 (CLAUDE.md 8.80, 8.81).
입력: voltra_results/mesh_study_nested/MN_X{판}_{단계}.txt (Report Output), voltra_inputs/mesh_study_nested/expected_hbcalc_steady.csv
사용: python examples/compare_mesh_study_nested.py"""
import os, sys, glob
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
from hbcalc.voltra_report import read_report
OFF = (0, 10, 22, 38, 58, 82, 113, 151, 198, 258, 333, 526)
E = pd.read_csv(os.path.join(ROOT, "voltra_inputs/mesh_study_nested/expected_hbcalc_steady.csv"))
rows = []
for f in sorted(glob.glob(os.path.join(ROOT, "voltra_results/mesh_study_nested/MN_*.txt"))):
    nm = os.path.basename(f)[:-4]
    try:
        cols, A = read_report(f)
    except Exception as e:
        print(nm, "읽기 실패:", e); continue
    r0 = A[0]; V = r0[7:31][0::2]; Vb = r0[7:31][1::2]
    qo = r0[2] - r0[1]                                   # 실외 순유출 (나감 - 들어옴)
    for _, e in E[E["파일"] == nm].iterrows():
        H = e[[f"표면_{o}mm" for o in OFF]].to_numpy(float); d = H - V
        ho = -e["순열류_영역1_W"]
        rows.append({"파일": nm, "방식": e["방식"], "2D노드": e["2D노드"], "평균절대": abs(d).mean(), "최대절대": abs(d).max(),
                     "0mm_차": d[0], "526mm_차": d[-1], "VOLTRA_0mm": V[0], "hbcalc_0mm": H[0], "VOLTRA_526mm": V[-1], "hbcalc_526mm": H[-1],
                     "ΔTs_VOLTRA": V[-1] - V[0], "ΔTs_차": (H[-1] - H[0]) - (V[-1] - V[0]),
                     "실외순유출_VOLTRA_W": qo, "실외순유출_hbcalc_W": ho, "열류_차_%": (ho - qo) / qo * 100})
df = pd.DataFrame(rows)
out = os.path.join(ROOT, "results/mesh_independence/nested_vs_voltra.csv"); df.round(5).to_csv(out, index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(df.round(4).to_string(index=False))
