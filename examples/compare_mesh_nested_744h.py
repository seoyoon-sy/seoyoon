"""중첩 격자 N0 ~ N2 744시간 VOLTRA 결과와 hbcalc 비교 (CLAUDE.md 8.89).
입력: voltra_results/mesh_study_nested_744h/MN_X{판}_N{r}_744h.txt, results/mesh_transient/raw.pkl (mesh_transient.py).
지표(야간 420시간): 12위치 표면 시간별 MAE, 최대, 0 mm 편향, ΔTs(526 - 0 mm 야간 평균) 차, 영역별 순열류 야간 평균 차(%).
VOLTRA 자체 수렴: 단계 사이 0 mm, 526 mm, ΔTs, 열류 변화.
출력: results/mesh_independence/nested_744h_vs_voltra.csv, nested_744h_voltra_steps.csv"""
import os, sys, pickle, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from hbcalc.voltra_report import read_report
N = 744
h = np.arange(N); NM = (((h % 24) >= 18) | ((h % 24) <= 7)) & (h >= 18) & (h <= 30 * 24 + 7)
R = pickle.load(open(os.path.join(ROOT, "results", "mesh_transient", "raw.pkl"), "rb"))
NAME = {1.6: "강함", 0.04: "중간", 0.0001: "약함"}

def voltra(x, L):
    p = os.path.join(ROOT, "voltra_results", "mesh_study_nested_744h", f"MN_X{x:g}_{L}_744h.txt")
    if not os.path.exists(p): return None
    _, A = read_report(p); A = A[:N]
    # 열 1~6: 색 2(실외), 색 1(왼쪽 실내), 색 7(오른쪽 실내) 들어옴, 나감 / 7~30: 출력 노드(위치마다 표면, 석고 뒤)
    F = {1: A[:, 1] - A[:, 2], 2: A[:, 3] - A[:, 4], 3: A[:, 5] - A[:, 6]}
    return dict(S=A[:, 7:31][:, 0::2].T, F=F)

def dts(S): return S[-1, NM].mean() - S[0, NM].mean()

rows, steps = [], []
for x in (1.6, 0.04, 0.0001):
    prev = None
    for L in ("N0", "N1", "N2"):
        V = voltra(x, L)
        if V is None: continue
        for meth in ("3D_cut1e-4", "3D_cut0", "2D"):
            M = R[(x, L, meth)]
            e = (M["S"] - V["S"])[:, NM]
            r = dict(판=x, 강도=NAME[x], 단계=L, 방식=meth, MAE=np.abs(e).mean(), 최대=np.abs(e).max(),
                     편향_0mm=e[0].mean(), 최대_0mm=np.abs(e[0]).max(), 최대_10mm이상=np.abs(e[1:]).max(),
                     dTs차=dts(M["S"]) - dts(V["S"]), 초과005=100 * (np.abs(e) > 0.05).mean())
            for z, nm in ((1, "실외"), (2, "왼쪽"), (3, "오른쪽")):
                r[f"열류_{nm}_%"] = 100 * (M["F"][z][NM].mean() / V["F"][z][NM].mean() - 1)
            rows.append(r)
        s = dict(판=x, 강도=NAME[x], 단계=L, V_0mm=V["S"][0, NM].mean(), V_526mm=V["S"][-1, NM].mean(), V_dTs=dts(V["S"]),
                 V_실외W=V["F"][1][NM].mean(), V_왼쪽W=V["F"][2][NM].mean(), V_오른쪽W=V["F"][3][NM].mean())
        if prev is not None:
            d = (V["S"] - prev["S"])[:, NM]
            s.update(변화_MAE=np.abs(d).mean(), 변화_최대=np.abs(d).max(), 변화_0mm=d[0].mean(), 변화_526mm=d[-1].mean(),
                     변화_10mm이상최대=np.abs(d[1:]).max(), 변화_dTs=dts(V["S"]) - dts(prev["S"]),
                     변화_실외_pct=100 * (V["F"][1][NM].mean() / prev["F"][1][NM].mean() - 1),
                     변화_실내_pct=100 * (V["F"][3][NM].mean() / prev["F"][3][NM].mean() - 1))
        steps.append(s); prev = V
o = os.path.join(ROOT, "results", "mesh_independence")
a = pd.DataFrame(rows).round(4); b = pd.DataFrame(steps).round(4)
a.to_csv(os.path.join(o, "nested_744h_vs_voltra.csv"), index=False, encoding="utf-8-sig")
b.to_csv(os.path.join(o, "nested_744h_voltra_steps.csv"), index=False, encoding="utf-8-sig")
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30)
print(a.to_string(index=False)); print(b.to_string(index=False))
