"""501호 학습 3일: 시트 Ti + 표면온도 오프셋을 쓰고, 그래도 안 맞는 12/24~27 구간만 실측 열류로 실내온도를 역산.
역산 구간은 점수에서 빼고, 그 뒤(12/28~)가 얼마나 좋아지는지 본다 (역산은 벽의 열 이력을 바로잡는 용도)."""
import sys; sys.path.insert(0, "src")
import pickle, numpy as np, pandas as pd
from multiprocessing import Pool
import explore_params as ep, final_compare as fc
U_, OUT, BLK = "501", fc.OUT, 360                       # 6시간 블록
T = pd.read_csv(OUT / "tsi_offset.csv", dtype={"unit": str})
LAM = float(T[(T.unit == U_) & (T.train_days == 3) & (T.W == 24)].lam.iloc[0])
OFF = pickle.load(open(OUT / "tsi_offset.pkl", "rb"))[(U_, 0, 24)][1]
TRS = float(pd.read_csv(OUT / "summary.csv", dtype={"unit": str}).query("unit == @U_ and train_days == 3 and case == 'tr_shift'").value.iloc[0])


def q_of(off, lam=LAM):
    return ep.sim(U_, {**ep.DEF, "tr_shift": TRS, "ti_off": off}, lam)[0]


def resp(j):
    e = np.zeros_like(OFF); e[j:j + BLK] = 1.0; return q_of(OFF + e)


if __name__ == "__main__":
    fc.prep(); qm, tr, mask = ep.data(U_)[2], ep.data(U_)[3][0], ep.data(U_)[5]
    idx = ep.mv.get(U_, True)[0].index; day = np.asarray((idx - idx[0]).total_seconds() / 86400)
    inv = (day >= 3) if "--all" in sys.argv else (day >= 3) & (day < 7) if "--gap" not in sys.argv else ep.mv.get(U_, True)[0].ti_filled.values; starts = np.where(inv)[0][::BLK]
    q0 = q_of(OFF)
    with Pool(4) as pool: Rs = pool.map(resp, starts)
    A = np.column_stack([r - q0 for r in Rs]); fit = inv & ~ep.mv.get(U_, True)[0].ti_filled.values   # 공백 구간 열류도 사용 가능
    fit = inv
    lamb = 1e-2 * len(starts); Dm = np.diff(np.eye(len(starts)), axis=0)                                 # 이웃 블록 매끄럽게
    M = A[fit].T @ A[fit] + lamb * Dm.T @ Dm; c = np.linalg.solve(M, A[fit].T @ (qm - q0)[fit])
    add = np.zeros_like(OFF)
    for j, cj in zip(starts, c): add[j:j + BLK] = cj
    rows, Q = [], {}
    for nm, off in [("시트 Ti + 복사온도 이동 (기존)", np.zeros_like(OFF)), ("+ 표면온도 오프셋", OFF), ("+ 표면온도 오프셋 + 12/24~27 역산", OFF + add)]:
        q0_, X, U = ep.sim(U_, {**ep.DEF, "tr_shift": TRS, "ti_off": off}, LAM); q, _ = ep.fitw(q0_, X, qm, tr); Q[nm] = q
        sc = lambda w: float(np.sqrt(np.mean((q - qm)[w] ** 2)))
        rows.append(dict(case=nm, U=U, train=sc(tr), d24_27=sc(mask & inv), d28=sc(mask & (day >= 7)), after3=sc(mask & (day >= 3))))
    R = pd.DataFrame(rows); R.to_csv(OUT / ("inverse_501_all.csv" if "--all" in sys.argv else "inverse_501_gap.csv" if "--gap" in sys.argv else "inverse_501.csv"), index=False); print(R.round(3).to_string(index=False))
    print("역산 블록 보정값(K):", np.round(c, 2))
    pickle.dump(dict(Q=Q, OFF=OFF, add=add, inv=inv), open(OUT / ("inverse_501_all.pkl" if "--all" in sys.argv else "inverse_501_gap.pkl" if "--gap" in sys.argv else "inverse_501.pkl"), "wb"))
