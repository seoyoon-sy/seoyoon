"""중첩 격자 N0 ~ N2 격자 수렴 그림 (CLAUDE.md 8.81). 입력 results/mesh_independence/nested_vs_voltra.csv
위: 12위치 표면온도 최대 절대오차(hbcalc - VOLTRA). 아래: 평면부 526 mm 표면온도(VOLTRA와 hbcalc 3방식).
사용: python examples/plot_mesh_nested.py  -> results/fig_mesh_nested_vs_voltra.png"""
import os, sys, glob
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for _f in fm.findSystemFonts():
    if "wqy" in _f.lower() or "WenQuanYi" in _f: fm.fontManager.addfont(_f)
plt.rcParams["font.family"] = ["WenQuanYi Zen Hei", "Malgun Gothic", "AppleGothic", "DejaVu Sans"]; plt.rcParams["axes.unicode_minus"] = False
D = pd.read_csv(os.path.join(ROOT, "results/mesh_independence/nested_vs_voltra.csv"))
D["판"] = D["파일"].str.extract(r"MN_X([\d.]+)_")[0].astype(float); D["단계"] = D["파일"].str[-2:]
M = {"2D": ("2D", "#257de0", "o"), "3D_cut0": ("3D 버리기 없음 (물리 해)", "#f47230", "s"), "3D_cut1e-4": ("3D VOLTRA 설정 (버리기 1e-4)", "#00b894", "^")}
NODES = {"N0": 986, "N1": 3787, "N2": 14837}; MIN = {"N0": 10, "N1": 5, "N2": 2.5}
fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))
for j, (x, title) in enumerate(((1.6, "강한 열교 (결로 방지 판 1.6)"), (0.0001, "약한 열교 (결로 방지 판 0.0001)"))):
    d = D[D["판"] == x]; lv = sorted(d["단계"].unique()); xs = range(len(lv))
    lab = [f"{l}\n최소 칸 {MIN[l]:g} mm\n2D 노드 {NODES[l]:,}" for l in lv]
    for k, (nm, c, mk) in M.items():
        s = d[d["방식"] == k].set_index("단계").loc[lv]
        ax[0, j].plot(xs, s["최대절대"], "-" + mk, color=c, lw=2, ms=8, label=nm)
        ax[1, j].plot(xs, s["hbcalc_526mm"], "-" + mk, color=c, lw=2, ms=8, label="hbcalc " + nm)
    v = d[d["방식"] == "2D"].set_index("단계").loc[lv]
    ax[1, j].plot(xs, v["VOLTRA_526mm"], "-D", color="#191919", lw=2, ms=8, label="VOLTRA (소수 둘째 자리)")
    ax[0, j].axhspan(0, 0.005, color="#efefef", zorder=0, label="VOLTRA 반올림 크기 (0.005)")
    ax[0, j].set_title(f"{title}\n12위치 표면온도 최대 오차 |hbcalc - VOLTRA|", fontsize=11); ax[0, j].set_ylabel("℃"); ax[0, j].set_ylim(0, None)
    ax[1, j].set_title("접합부에서 먼 526 mm 표면온도", fontsize=11); ax[1, j].set_ylabel("℃")
    for a in ax[:, j]:
        a.set_xticks(list(xs)); a.set_xticklabels(lab, fontsize=8); a.grid(alpha=.3); a.legend(fontsize=8)
        a.spines[["top", "right"]].set_visible(False)
fig.suptitle("중첩 격자 수렴 시험: 정상상태, 출력 노드는 모든 단계에서 같은 위치 (N3는 VOLTRA 계산 불가로 제외, 강한 열교 N1은 결과 대기)", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "results", "fig_mesh_nested_vs_voltra.png"), dpi=140)
print("saved")
