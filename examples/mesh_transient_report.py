"""744시간 과도 격자 수렴 집계 (CLAUDE.md 8.88). 입력 results/mesh_transient/raw.pkl (mesh_transient.py).
기준: 2D는 2D N3, 3D는 같은 방식 N2와 '추정 N3' = 3D N2 + (2D N3 - 2D N2) (z 효과가 격자와 거의 무관, 8.81, 8.83).
지표: 야간(420시간) 시간별 12위치 표면 MAE, 최대, 0 mm 야간평균 차, ΔTs(526 - 0 mm 야간평균) 차, 영역별 순열류 야간평균 차(%).
출력: results/mesh_transient/summary.csv, steps.csv"""
import os, pickle, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = pickle.load(open(os.path.join(ROOT, "results", "mesh_transient", "raw.pkl"), "rb"))
h = np.arange(744); NM = (((h % 24) >= 18) | ((h % 24) <= 7)) & (h >= 18) & (h <= 30 * 24 + 7)
PL = (1.6, 0.04, 0.0001); NAME = {1.6: "강함", 0.04: "중간", 0.0001: "약함"}

def cmp(a, ref):
    d = (a["S"] - ref["S"])[:, NM]
    dTs = lambda r: r["S"][-1, NM].mean() - r["S"][0, NM].mean()
    out = dict(MAE=np.abs(d).mean(), MAX=np.abs(d).max(), d0=d[0].mean(), d0_max=np.abs(d[0]).max(),
               d10plus_max=np.abs(d[1:]).max(), dTs=dTs(a) - dTs(ref))
    for z, nm in ((1, "out"), (2, "left"), (3, "right")):
        out[f"F{nm}_%"] = 100 * (a["F"][z][NM].mean() / ref["F"][z][NM].mean() - 1)
    return out

def est3(x, v):  # 추정 N3
    r2, d2, d3 = R[(x, "N2", v)], R[(x, "N2", "2D")], R[(x, "N3", "2D")]
    return dict(S=r2["S"] + d3["S"] - d2["S"], F={z: r2["F"][z] + d3["F"][z] - d2["F"][z] for z in (1, 2, 3)})

rows, steps = [], []
for x in PL:
    for v in ("2D", "3D_cut0", "3D_cut1e-4"):
        lv = ["N0", "N1", "N2", "N3"] if v == "2D" else ["N0", "N1", "N2"]
        ref = R[(x, "N3", "2D")] if v == "2D" else est3(x, v)
        for L in lv:
            rows.append(dict(판=x, 강도=NAME[x], 방식=v, 단계=L, 기준="N3" if v == "2D" else "추정N3", sec=R[(x, L, v)]["sec"], **cmp(R[(x, L, v)], ref)))
        for a, b in zip(lv[:-1], lv[1:]):
            steps.append(dict(판=x, 강도=NAME[x], 방식=v, 단계=f"{a}->{b}", **cmp(R[(x, b, v)], R[(x, a, v)])))
        if v != "2D":
            steps.append(dict(판=x, 강도=NAME[x], 방식=v, 단계="N2->추정N3", **cmp(est3(x, v), R[(x, "N2", v)])))
    # 3D 두 방식 사이, VOLTRA 설정이 물리 해에서 얼마나 떨어지나
    for L in ("N0", "N1", "N2"):
        steps.append(dict(판=x, 강도=NAME[x], 방식="cut1e-4 - cut0", 단계=L, **cmp(R[(x, L, "3D_cut1e-4")], R[(x, L, "3D_cut0")])))
    steps.append(dict(판=x, 강도=NAME[x], 방식="3D_cut0 - 2D", 단계="N2", **cmp(R[(x, "N2", "3D_cut0")], R[(x, "N2", "2D")])))
o = os.path.join(ROOT, "results", "mesh_transient")
pd.DataFrame(rows).round(5).to_csv(os.path.join(o, "summary.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame(steps).round(5).to_csv(os.path.join(o, "steps.csv"), index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(pd.DataFrame(rows).round(4).to_string()); print(pd.DataFrame(steps).round(4).to_string())
