"""시험: 실내 대류계수를 크게 하면 표면온도는 맞지만 열류가 너무 출렁여 나빠짐 (607·501호).
열류계 응답 지연 lag_q (열류계 판·접착층의 열용량: 측정 열류만 늦춰지고 표면온도는 그대로)를 더하면 둘 다 맞는지 본다.
607호 학습 3일, 복사온도 이동 -90분. hci x lag_q 격자, λ 는 열류로 (Brent), 평가 방식은 joint_fit 과 같음."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, itertools
from multiprocessing import Pool
import explore_params as ep, final_compare as fc, joint_fit as jf
_P = jf.P
def ev2(a):
    u, N, x, lq = a; jf.P = lambda u, N, x: {**_P(u, N, x), "lag_q": lq}; r = jf.ev((u, N, x)); r["lag_q"] = lq; return r
if __name__ == "__main__":
    fc.prep(); u = sys.argv[1] if len(sys.argv) > 1 else "607"; sh = jf.SHIFT0[u]
    J = [(u, 3, dict(hci=h, tr_shift=sh, c=0.0, ti_off=0.0, to_off=0.0), lq) for h, lq in itertools.product([1.7, 2.5, 3.0, 3.5], [0, 15, 30, 45, 60, 90])]
    with Pool(2) as pool: R = pool.map(ev2, J)
    T = pd.DataFrame(R); T.to_csv(fc.OUT / f"lagq_test_{u}.csv", index=False); pd.set_option("display.width", 200)
    print(T[["hci", "lag_q", "lam", "U", "J", "q_train", "q_after", "tsi_train", "tsi_after", "tsi_bias_after"]].round(3).to_string(index=False))
