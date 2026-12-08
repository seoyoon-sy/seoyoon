"""ISO 9869 평균법 U = Σq / Σ(Ti - To) 를 실측 열류와 시뮬레이션 열류에 똑같이 적용해 비교 (VOLTRA 파일의 비교 구간).
시뮬레이션: 607 은 VOLTRA 결과, 나머지는 같은 격자의 1차원 결과. 606 은 측정 전체 판(커밋 f209cba)의 기대값.
실행: python src/u_average_method.py    결과: results/u_average_method.csv"""
import sys, subprocess, io
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from compare_voltra_501 import read_report

ROOT = Path(__file__).resolve().parents[1]
U_PROP = {"606": 0.7646, "607": 0.6052, "501": 0.7711}
CONV = {"606": "2022-12-30", "607": "2022-12-31", "501": "2022-12-28"}


def expected(u):
    if u == "606":
        txt = subprocess.run(["git", "show", "f209cba:hfm_correction/data/voltra/opt_606/expected_wall1d.csv"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        e = pd.read_csv(io.StringIO(txt))
    else:
        e = pd.read_csv(ROOT / f"data/voltra/opt_{u}/expected_wall1d.csv")
    e["t"] = pd.to_datetime(e.t, format="mixed"); return e


rows = []
for u in ["606", "607", "501"]:
    e = expected(u); c = e["compare"].values == 1
    vt = ROOT / f"data/voltra/opt_{u}/voltra_out/wall_{u}_opt.txt"
    qs, src = (read_report(vt).q_in.values, "VOLTRA") if vt.exists() and u != "606" else (e.q_in_voltragrid.values, "1차원")
    dTm = (e.Ti_meas - e.To_meas).values; dTi = (e.TI_input - e.TO_input).values
    for nm, k in [("비교 구간 전체", c), ("수렴 뒤", c & (e.t >= CONV[u]).values)]:
        rows.append(dict(호실=u, 구간=nm, 시작=e.t[k].iloc[0], 끝=e.t[k].iloc[-1], 시뮬=src,
                         실측q_측정온도차=e.q_meas.values[k].sum() / dTm[k].sum(), 시뮬q_측정온도차=qs[k].sum() / dTm[k].sum(),
                         시뮬q_입력온도차=qs[k].sum() / dTi[k].sum(), 물성치U=U_PROP[u]))
R = pd.DataFrame(rows); R.to_csv(ROOT / "results/u_average_method.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 220); print(R.round(3).to_string(index=False))
