"""롤링 검증 — 호실별 동시 맞춤(joint_fit.csv)이 고른 경계조건을 고정하고, 창을 하루씩 밀며 λ 만 다시 맞춤.
학습 3일 창에는 3일 첫 창에서 고른 값, 7일 창에는 7일 첫 창에서 고른 값을 씀 (검증 자료로 고른 값 없음).
복도 완화 c 를 고른 호실은 기준온도를 창 안 복도 평균으로 두고 창마다 따로 계산. 평가 방식은 rolling.py 와 같음."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from multiprocessing import Pool
import explore_params as ep, final_compare as fc, rolling as rl
from calibrate_cap import parabola
OUT = fc.OUT; JF = pd.read_csv(OUT / "joint_fit.csv", dtype={"unit": str})
SUF = "" if set(JF.N) >= set(rl.NS) else "_" + "_".join(f"{n}d" for n in sorted(set(JF.N)))   # 일부 학습일만 끝났을 때 꼬리표


def P(x, ref=0.0):
    p = {**ep.DEF, "tr_shift": float(x.tr_shift), "hci": float(x.hci), "ti_off": float(x.ti_off), "to_off": float(x.to_off), "tr_off": float(x.tr_off)}
    if x.c: p.update(tro_damp=float(x.c), tro_ref=ref)
    return p


if __name__ == "__main__":
    fc.prep(); rows, daily, Q = [], [], {}
    with Pool(4) as pool:
        for u in ep.UNITS:
            W, day = rl.windows(u); L = rl.lgrid(u); To = ep.data(u)[1]; jobs = []
            for N in rl.NS:
                if not ((JF.unit == u) & (JF.N == N)).any(): continue     # 아직 계산 안 끝난 학습일
                x = JF[(JF.unit == u) & (JF.N == N)].iloc[0]; ii = [i for i, w in enumerate(W) if w[0] == N]
                if x.c:      # 창마다 기준온도가 달라 따로
                    for i in ii:
                        p = P(x, float(To[W[i][2]].mean())); sc = pool.map(rl.sse_job, [(u, p, l, i) for l in L])
                        jobs.append((u, "joint", p, parabola(L, np.array([r[1][i] for r in sc]))[0], i))
                else:
                    p = P(x); sc = pool.map(rl.sse_job, [(u, p, l, None) for l in L]); S = np.array([r[1] for r in sc])
                    jobs += [(u, "joint", p, parabola(L, S[:, i])[0], i) for i in ii]
            for row, dl, q30 in pool.map(rl.pred_job, jobs):
                rows.append(row); daily += dl; Q[f"{u}_{row['N']}_{row['s']}_{row['case']}"] = q30
            pd.DataFrame(rows).to_csv(OUT / f"rolling_joint{SUF}.csv", index=False); pd.DataFrame(daily).to_csv(OUT / f"rolling_daily_joint{SUF}.csv", index=False)
            print(u, "done", flush=True)
    np.savez_compressed(OUT / f"rolling_q30_joint{SUF}.npz", **Q)
    R = pd.DataFrame(rows); pd.set_option("display.width", 250)
    print(R.groupby(["unit", "N", "case"])[["U", "train", "outside", "after", "tsi_outside", "tsi_bias_outside"]].agg(["mean", "std"]).round(3).to_string())
