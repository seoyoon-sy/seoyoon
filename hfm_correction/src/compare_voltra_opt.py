"""온도 최적화 VOLTRA 결과(리포트 .txt) 비교: VOLTRA vs 1차원 기대값, VOLTRA vs 실측.
실행: python src/compare_voltra_opt.py 607    입력: data/voltra/opt_<세대>/voltra_out/wall_<세대>_opt.txt    결과: 같은 폴더 summary.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from compare_voltra_501 import read_report

ROOT = Path(__file__).resolve().parents[1]
for u in sys.argv[1:]:
    D = ROOT / f"data/voltra/opt_{u}"; v = read_report(D / f"voltra_out/wall_{u}_opt.txt"); e = pd.read_csv(D / "expected_wall1d.csv")
    assert (v.time_s.values == e.time_s.values).all()
    c = e["compare"].values == 1; A = np.ones(len(e), bool); qm = e.q_meas.values
    h = lambda a: float(np.nanstd(pd.Series(np.where(c, a - qm, np.nan)).rolling(60, center=True, min_periods=30).mean()))
    rows = []
    for nm, a, b, m in [("q: VOLTRA - 1차원", v.q_in.values, e.q_in_voltragrid.values, A), ("Tsi: VOLTRA - 1차원", v.Tsi.values, e.Tsi_voltragrid.values, A),
                        ("q: VOLTRA - 실측", v.q_in.values, qm, c), ("q: 보정 전 입력 1차원 - 실측", e.q_in_raw_input.values, qm, c),
                        ("Tsi: VOLTRA - 실측", v.Tsi.values, e.Tsi_meas.values, c)]:
        r = (a - b)[m]
        rows.append(dict(항목=nm, RMSE=np.sqrt((r ** 2).mean()), 평균편차=r.mean(), 최대=np.abs(r).max(),
                         시간평균오차=h(a) if nm.startswith("q:") and "실측" in nm else np.nan))
    S = pd.DataFrame(rows); S.to_csv(D / "voltra_out/summary.csv", index=False)
    print(u); print(S.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
