"""격자 수렴 최종 정리 표와 그림 (CLAUDE.md 8.83). 입력 results/mesh_final/raw.pkl (mesh_final.py), results/mesh_independence/nested_vs_voltra.csv (VOLTRA N0 ~ N2).
기준(참값 대용): 같은 방식의 가장 촘촘한 단계. 단계별 차이와 관측 수렴 차수 p = log2(|N1 - N0| / |N2 - N1|) (N3 가 있으면 N1, N2, N3 로도).
출력: results/mesh_final/summary.csv, results/fig_mesh_final.png"""
import os, sys, pickle
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "examples"))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from make_mesh_study_nested import OFF
fm.fontManager.addfont("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc")
plt.rcParams.update({"font.family": "WenQuanYi Zen Hei", "axes.unicode_minus": False})
D = os.path.join(ROOT, "results", "mesh_final"); res = pickle.load(open(os.path.join(D, "raw.pkl"), "rb"))
CASES = ("강함", "중간", "약함"); XV = {"강함": 1.6, "중간": 0.04, "약함": 0.0001}
LEVELS = ("N0", "N1", "N2", "N3"); MINC = {"N0": 10, "N1": 5, "N2": 2.5, "N3": 1.25}
METH = {"2D": ("2D", "#257de0", "o"), "3D_cut0": ("3D 버리기 없음 (물리 해)", "#f47230", "s"), "3D_cut1e-4": ("3D VOLTRA 설정", "#00b894", "^")}
V = pd.read_csv(os.path.join(ROOT, "results/mesh_independence/nested_vs_voltra.csv"))
def volt(c, lv, col):
    x = V[(V["파일"] == f"MN_X{XV[c]:g}_{lv}") & (V["방식"] == "2D")]
    return float(x[col].iloc[0]) if len(x) else np.nan
rows = []
for c in CASES:
    for mt in METH:
        lv = [l for l in LEVELS if (c, l, mt) in res]
        if not lv: continue
        ref = res[(c, lv[-1], mt)]
        for l in lv:
            r = res[(c, l, mt)]; d = r["Ts"] - ref["Ts"]
            rows.append({"케이스": c, "방식": mt, "단계": l, "최소칸_mm": MINC[l], "2D노드": r["nodes2d"], "3D노드(z21평면)": r["nodes2d"] * 21 if mt != "2D" else None,
                         "계산초": round(r["sec"], 1), "0mm": r["Ts"][0], "526mm": r["Ts"][-1], "ΔTs": r["Ts"][-1] - r["Ts"][0], "Ψ": r["psi"],
                         "방별열류_W": np.mean(r["phis"]), "기준": lv[-1], "0mm_기준차": d[0], "12위치_최대기준차": abs(d).max(),
                         "ΔTs_기준차": (r["Ts"][-1] - r["Ts"][0]) - (ref["Ts"][-1] - ref["Ts"][0]), "Ψ_기준차": r["psi"] - ref["psi"]})
S = pd.DataFrame(rows)
def order(v):
    a, b = abs(v[1] - v[0]), abs(v[2] - v[1])
    return np.log2(a / b) if a > 0 and b > 0 else np.nan
ordr = []
for (c, mt), g in S.groupby(["케이스", "방식"], sort=False):
    g = g.set_index("단계")
    for qty in ("0mm", "ΔTs", "Ψ"):
        o = {"케이스": c, "방식": mt, "값": qty, "p(N0,N1,N2)": order(g.loc[["N0", "N1", "N2"], qty].values)}
        if "N3" in g.index: o["p(N1,N2,N3)"] = order(g.loc[["N1", "N2", "N3"], qty].values)
        ordr.append(o)
S.round(5).to_csv(os.path.join(D, "summary.csv"), index=False, encoding="utf-8-sig")
O = pd.DataFrame(ordr); O.round(2).to_csv(os.path.join(D, "order.csv"), index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(S[["케이스", "방식", "단계", "2D노드", "계산초", "0mm", "526mm", "ΔTs", "Ψ", "0mm_기준차", "12위치_최대기준차", "ΔTs_기준차", "Ψ_기준차"]].round(4).to_string(index=False))
print(O.round(2).to_string(index=False))
# 그림: 열 = 케이스, 행 = 0 mm 표면온도, ΔTs, Ψ
fig, ax = plt.subplots(3, 3, figsize=(15, 11.5))
for j, c in enumerate(CASES):
    for mt, (lab, col, mk) in METH.items():
        g = S[(S["케이스"] == c) & (S["방식"] == mt)]
        if g.empty: continue
        xs = [LEVELS.index(l) for l in g["단계"]]
        for i, q in enumerate(("0mm", "ΔTs", "Ψ")):
            ax[i, j].plot(xs, g[q], "-" + mk, color=col, lw=2, ms=7, label=lab)
    if c != "중간":
        xs = [0, 1, 2]
        ax[0, j].plot(xs, [volt(c, l, "VOLTRA_0mm") for l in LEVELS[:3]], "D", color="#191919", ms=7, label="VOLTRA (소수 둘째 자리)")
        ax[1, j].plot(xs, [volt(c, l, "ΔTs_VOLTRA") for l in LEVELS[:3]], "D", color="#191919", ms=7, label="VOLTRA")
    for i, (q, u) in enumerate((("접합부 0 mm 표면온도", "℃"), ("ΔTs (526 mm - 0 mm)", "℃"), ("정상상태 Ψ (TRISCO 조건)", "W/(m·K)"))):
        a = ax[i, j]; a.set_xticks(range(4)); a.set_xticklabels([f"{l}\n{MINC[l]:g} mm" for l in LEVELS], fontsize=8.5)
        a.set_title(f"{c} (결로 방지 판 {XV[c]:g}): {q}", loc="left", fontsize=10.5); a.set_ylabel(u); a.grid(alpha=.3)
        a.spines[["top", "right"]].set_visible(False)
    ax[0, j].legend(fontsize=8)
fig.suptitle("격자 수렴 최종 정리: 중첩 격자 N0 ~ N3 (칸을 반씩 쪼갬, 출력 위치 같음), 정상상태. 3D N3 는 메모리 부족으로 계산하지 못함(2D 와 3D 의 단계별 변화는 거의 같음)", fontsize=12.5, x=0.01, ha="left")
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "results", "fig_mesh_final.png"), dpi=130); print("saved")
