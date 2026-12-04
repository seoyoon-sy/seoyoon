"""VOLTRA 501호 7일 결과(리포트 .txt, RTF)와 1차원 모사 코드 기대값 비교. 결과: results/verify/voltra_501_7d.*"""
import re
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/voltra/501_7d"
OUT = ROOT / "results/verify"


def read_report(path):
    """열: 시간 s, 출력 노드 1 (실외 표면, y=15), 출력 노드 2 (실내 표면, y=32), 실외(색 170) 들어옴/나감, 실내(색 174) 들어옴/나감 W.
    모델 면적 1 m x 1 m 이므로 W = W/m2."""
    rows = []
    for l in open(path, encoding="latin-1"):
        m = re.search(r"cf0\s+(\d+)\t([-\d.\t ]+)\\plain", l)
        if m:
            rows.append([float(m.group(1))] + [float(x) for x in m.group(2).split()])
    v = pd.DataFrame(rows, columns=["time_s", "Tso", "Tsi", "ext_in", "ext_out", "int_in", "int_out"])
    v["q_in"] = v.int_in - v.int_out
    return v


if __name__ == "__main__":
    v = read_report(D / "voltra_out/wall_501_7d.txt")
    v.to_csv(D / "voltra_out/voltra_501_7d.csv", index=False)
    e = pd.read_csv(D / "expected_wall1d.csv", parse_dates=["t"])
    assert (v.time_s.values == e.time_s.values).all()
    rows = []
    for nm, a, b in [("Tsi (K)", v.Tsi, e.Tsi_voltragrid), ("Tso (K)", v.Tso, e.Tso_voltragrid), ("q_in (W/m2)", v.q_in, e.q_in_voltragrid)]:
        r = a - b
        rows.append(dict(항목=nm, RMSE=np.sqrt((r ** 2).mean()), 최대=r.abs().max(), 평균편차=r.mean()))
    rows.append(dict(항목="출력 반올림(0.01)만의 RMSE", RMSE=0.01 / np.sqrt(12), 최대=0.005, 평균편차=0.0))
    s = pd.DataFrame(rows); s.to_csv(OUT / "voltra_501_7d_summary.csv", index=False)
    print(s.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, matplotlib.dates as mdates
    fig, axs = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    axs[0].plot(e.t, e.q_meas, color="#bbbbbb", lw=0.6, label="measured q (HFM)")
    axs[0].plot(e.t, v.q_in, color="#1f77b4", lw=1.4, label="VOLTRA (3D grid)")
    axs[0].plot(e.t, e.q_in_voltragrid, color="#d62728", lw=0.8, ls="--", label="1D code, same grid")
    axs[0].set_ylabel("q, W/m²"); axs[0].legend(frameon=False, ncol=3, loc="upper left"); axs[0].grid(alpha=.3)
    axs[0].set_ylim(0, 22)
    axs[1].plot(e.t, v.q_in - e.q_in_voltragrid, color="#1f77b4", lw=0.6)
    axs[1].axhspan(-0.005, 0.005, color="#cccccc", alpha=.5, lw=0, label="±0.005 (VOLTRA output rounding)")
    axs[1].set_ylabel("VOLTRA − 1D\nW/m²"); axs[1].legend(frameon=False, loc="upper left"); axs[1].grid(alpha=.3)
    axs[1].xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    fig.suptitle("501, 7 days, λ 0.092703: VOLTRA vs 1D code (interior surface heat flux)")
    fig.tight_layout(); fig.savefig(OUT / "fig_voltra_vs_1d_501.png", dpi=150)
