"""학습 3일 창의 시작일 비교: 첫날부터(12/21~23) vs 둘째 날부터(12/22~24). 평가는 두 경우 모두 12/25~ 로 같게."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from multiprocessing import Pool
import explore_params as ep, final_compare as fc
from calibrate_cap import parabola
OUT = fc.OUT; SH = np.arange(-120, 1, 15.); STARTS = [0, 1]


def setwin(u, s0):
    D = ep.data(u); day = np.arange(len(D[0])) / 1440
    tr = D[5] & (day >= s0) & (day < s0 + 3) & (day >= 0.125)
    ep._D[u] = D[:3] + ([tr],) + D[4:]


def job(a):
    u, s0, sh = a; setwin(u, s0); p = {**ep.DEF, "tr_shift": sh}
    return [fc.task((u, p, l))[0][0] for l in fc.LAMS]


if __name__ == "__main__":
    fc.prep(); base = {u: ep.data(u) for u in ep.UNITS}
    J = [(u, s0, sh) for u in ep.UNITS for s0 in STARTS for sh in SH]
    with Pool(4) as pool: R = pool.map(job, J)
    G = pd.DataFrame([dict(unit=u, s0=s0, sh=sh, lam=l, sse=v) for (u, s0, sh), r in zip(J, R) for l, v in zip(fc.LAMS, r)])
    rows = []; GR = pd.read_csv(OUT / "grid.csv", dtype={"unit": str})
    for u in ep.UNITS:
        for s0 in STARTS:
            ep._D[u] = base[u]; setwin(u, s0); Ti, To, qm, trs, te, mask = ep.data(u); tr = trs[0]
            idx = ep.mv.get(u, True)[0].index; day = np.asarray((idx - idx[0]).total_seconds() / 86400)
            W = {"after4": mask & (day >= 4), "d25_27": mask & (day >= 4) & (day < 7), "d28": mask & (day >= 7)}
            sc = lambda q: {k: float(np.sqrt(np.mean((q - qm)[w] ** 2))) for k, w in W.items()}
            g0 = G[(G.unit == u) & (G.s0 == s0)]
            gl = g0[g0.sh == 0].sort_values("lam"); lam, _, _ = parabola(gl.lam.values, gl.sse.values)
            q0, X, U = ep.sim(u, ep.DEF, lam); q, _ = ep.fitw(q0, X, qm, tr)
            rows.append(dict(unit=u, start=s0 + 1, case="λ만", sh=0, lam=lam, U=U, train=float(np.sqrt(np.mean((q - qm)[tr] ** 2))), **sc(q)))
            # 보정 없음 기준 (같은 창의 Σq/ΣΔT)
            Ua = qm[tr].sum() / (Ti - To)[tr].sum(); gg = GR[(GR.unit == u) & (GR["var"] == "lam")].sort_values("lam")
            lam_h = float(np.interp(Ua, gg.U.values, gg.lam.values))
            q0, X, _ = ep.sim(u, ep.DEF, lam_h); q, _ = ep.fitw(q0, X, qm, tr)
            rows.append(dict(unit=u, start=s0 + 1, case="보정 없음", sh=np.nan, lam=lam_h, U=Ua, train=float(np.sqrt(np.mean((q - qm)[tr] ** 2))), **sc(q)))
            best = None
            for sh, gs in g0.groupby("sh"):
                gs = gs.sort_values("lam"); lam, s, _ = parabola(gs.lam.values, gs.sse.values)
                if best is None or s < best[2]: best = (sh, lam, s)
            sh, lam, _ = best; p = {**ep.DEF, "tr_shift": sh}; q0, X, U = ep.sim(u, p, lam); q, _ = ep.fitw(q0, X, qm, tr)
            rows.append(dict(unit=u, start=s0 + 1, case="λ + 복사온도 이동", sh=sh, lam=lam, U=U, train=float(np.sqrt(np.mean((q - qm)[tr] ** 2))), **sc(q)))
        ep._D[u] = base[u]
    T = pd.DataFrame(rows); T.to_csv(OUT / "train_shift_start.csv", index=False); pd.set_option("display.width", 200)
    print(T.round(3).to_string(index=False))
