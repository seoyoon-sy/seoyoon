"""단일 인자 훑기 중간 점검: 다 계산된 (호실, 인자, 학습일) 묶음 중 '유의미한' 것만 출력.
유의미 = 학습이 고른 값이 범위 끝이 아니고, 검증 오차가 기준(인자 없음)보다 5% 이상 줄고, U 변화가 3% 이내."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from bc_sweep_fine import SW
T = pd.read_csv("results/final/bc_sweep_fine.csv", dtype={"unit": str}).drop_duplicates(["unit", "train_days", "var", "value"])
D0 = dict(ti_off=0, tr_off=0, hci=1.7, to_off=0, hco=4.2, c=0); out = []; full = 0
for (u, N, k), g in T.groupby(["unit", "train_days", "var"]):
    if not set(np.round(SW[k], 3)) <= set(np.round(g.value, 3)): continue
    full += 1; b0 = T[(T.unit == u) & (T.train_days == N) & (T["var"] == "ti_off") & np.isclose(T.value, 0)]
    if b0.empty: continue
    b0 = b0.iloc[0]; bt = g.loc[g.train.idxmin()]; edge = bt.value in (g.value.min(), g.value.max())
    dv = (bt.after / b0.after - 1) * 100; du = (bt.U / b0.U - 1) * 100
    if not edge and dv <= -5 and abs(du) <= 3: out.append(f"{u} {N}일 {k}={bt.value:g}: 검증 {b0.after:.3f}->{bt.after:.3f} ({dv:+.0f}%), U {b0.U:.3f}->{bt.U:.3f} ({du:+.1f}%)")
print("full", full); print("\n".join(out))
