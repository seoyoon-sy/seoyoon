"""501호 실내온도 공백(12/26 01:28 ~ 12/27 11:21) 채우는 방법에 따른 학습 3일 결과.
평가는 학습 이후 전체(4일째~), 12/24~27, 12/28~ 로 나눠 본다. 공백 구간 자체는 점수에서 뺀다."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from multiprocessing import Pool
import explore_params as ep, final_compare as fc, calibrate_delta as cd
from calibrate_cap import parabola
U_ = "501"; OUT = fc.OUT; SH = np.arange(-120, 1, 15.)


def fills():
    d = ep.mv.get(U_, True)[0]; k = np.where(d.ti_filled.values)[0]; a, b = k[0] - 1, k[-1] + 1
    raw = d.Ti.values.copy(); Tsi = cd.smooth(d.Tsi.values); q = d.q.values; o = {"sheet": raw.copy()}
    x = raw.copy(); x[k] = np.interp(k, [a, b], [raw[a], raw[b]]); o["linear"] = x
    d0, d1 = np.mean((raw - Tsi)[a - 360:a]), np.mean((raw - Tsi)[b:b + 360])
    x = raw.copy(); x[k] = Tsi[k] + np.interp(k, [a, b], [d0, d1]); o["tsi"] = x       # 표면온도 + (앞뒤 공기-표면 차 보간)
    h = q[a - 1440:a].sum() / (raw - Tsi)[a - 1440:a].sum()                             # 공백 직전 하루로 정한 비율 (참고용: 열류 사용)
    x = raw.copy(); x[k] = Tsi[k] + cd.smooth(q)[k] / h; o["flux_ref"] = x
    return {n: cd.smooth(v) for n, v in o.items()}, k


FILLS, GAP = fills()


def job(a):
    fill, sh = a; D = ep.data(U_); ep._D[U_] = (FILLS[fill],) + D[1:]
    p = {**ep.DEF, "tr_shift": sh}; S = [fc.task((U_, p, l))[0][0] for l in fc.LAMS]
    lam, sse, _ = parabola(fc.LAMS, np.array(S)); q, U = fc.predict(U_, p, lam, 0)
    return dict(fill=fill, tr_shift=sh, lam=lam, U=U, train_sse=sse), q


if __name__ == "__main__":
    fc.prep(); J = [(f, s) for f in FILLS for s in SH]
    with Pool(4) as pool: R = pool.map(job, J)
    qm = ep.data(U_)[2]; m = ep.data(U_)[5].copy(); idx = ep.mv.get(U_, True)[0].index
    day = np.asarray((idx - idx[0]).total_seconds() / 86400)
    W = {"after3": m & (day >= 3), "d24_27": m & (day >= 3) & (day < 7), "d28": m & (day >= 7)}
    rows, Q = [], {}
    for (f, s), (r, q) in zip(J, R):
        r.update({k: float(np.sqrt(np.mean((q - qm)[w] ** 2))) for k, w in W.items()}); rows.append(r); Q[(f, s)] = q
    T = pd.DataFrame(rows); T.to_csv(OUT / "gap_501.csv", index=False)
    B = T.loc[T.groupby("fill").train_sse.idxmin()]; pd.set_option("display.width", 200)
    print(B.round(3).to_string(index=False))
    # 기준(보정 없음) 은 공백 채우는 방법마다 다시 계산
    base = []
    for f in FILLS:
        D = ep.data(U_); ep._D[U_] = (FILLS[f],) + D[1:]; Ti, To = FILLS[f], D[1]; tr = D[3][0]
        Ua = qm[tr].sum() / (Ti - To)[tr].sum()
        g = pd.read_csv(OUT / "grid.csv", dtype={"unit": str}); g = g[(g.unit == U_) & (g["var"] == "lam")].sort_values("lam")
        lam_h = float(np.interp(Ua, g.U.values, g.lam.values)); q, _ = fc.predict(U_, ep.DEF, lam_h, 0)
        base.append(dict(fill=f, **{k: float(np.sqrt(np.mean((q - qm)[w] ** 2))) for k, w in W.items()})); Q[(f, "hfm")] = q
    print(pd.DataFrame(base).round(3).to_string(index=False))
    pd.DataFrame(base).to_csv(OUT / "gap_501_hfm.csv", index=False)
    import pickle; pickle.dump(dict(Q=Q, FILLS=FILLS, GAP=GAP), open(OUT / "gap_501.pkl", "wb"))
