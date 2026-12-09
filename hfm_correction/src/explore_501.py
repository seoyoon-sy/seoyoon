"""501호 오차 줄이기: 경우를 나눠 차례로 시험 (모두 학습 기간 오차로만 값을 고름, 검증은 8일째부터).
관찰: 501 은 하루 평균 오차가 하루 평균 실내온도와 강하게 반비례 (R² 0.56, -0.43 W/m² per K).
      방이 따뜻한 날일수록 실측 열류가 모델보다 더 커짐 -> 벽 앞 실내 환경온도가 센서 공기온도보다 더 크게 오르내림.
      바닥 난방을 세게 틀수록 바닥 표면(복사)이 공기보다 훨씬 뜨거워지는 것과 맞음.
경우 묶음:
  A  ti_off      실내 온도 상수 오프셋 (공기 + 복사)
  B  tr_off      실내 복사온도만 상수 오프셋
  C  tr_gain     실내 복사온도 기울기: Tr = Ti + g (Ti - Tref)   (Tref = 첫 3일 평균 실내온도)
  D  ti_gain     실내 온도(공기 + 복사) 기울기
  E  tr_gain × tr_shift
  F  tr_gain × tr_off   (복사온도 = Ti 의 1차식, 기울기 + 절편)
  G  빈 구간(12/26 01:28 ~ 12/27 11:21) 실내온도 채우는 방법 × {λ만, 복사온도 -40분}
     inverse: 지금 쓰는 벽 모델 역산 값 / linear: 앞뒤 직선 / prevday: 하루 전 같은 시각 + 앞뒤 맞춤 / const: 앞뒤 하루 평균
실행: python src/explore_501.py [묶음 ...]    결과: results/explore_501/<묶음>.csv"""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import make_voltra_delta as mv
import calibrate_delta as cd
import explore_params as ep
import final_compare as fc
from calibrate_cap import parabola

U_ = "501"; OUT = fc.OUT.parent / "explore_501"; OUT.mkdir(parents=True, exist_ok=True)
GAINS = np.array([-0.5, -0.25, 0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0])
FILLS = {}


def fills():
    d = mv.get(U_, True)[0]; f = d.ti_filled.values; k = np.where(f)[0]; a, b = k[0] - 1, k[-1] + 1
    raw = d.Ti.values.copy(); out = {"inverse": raw.copy()}
    lin = raw.copy(); lin[k] = np.interp(k, [a, b], [raw[a], raw[b]]); out["linear"] = lin
    pv = raw.copy(); src = raw[k - 1440].copy(); ramp = np.interp(k, [a, b], [raw[a] - raw[a - 1440], raw[b] - raw[b - 1440]]); pv[k] = src + ramp
    out["prevday"] = pv
    cs = raw.copy(); cs[k] = 0.5 * (raw[a - 1440:a].mean() + raw[b:b + 1440].mean()); out["const"] = cs
    return {n: cd.smooth(v) for n, v in out.items()}


def ev(a):
    grp, fill, kv = a
    D = ep._D[U_]; ep._D[U_] = (FILLS[fill],) + D[1:]
    p = {**ep.DEF, "gain_ref": TREF, **kv}; S = np.array([fc.task((U_, p, l))[0] for l in fc.LAMS]); out = []
    for wi, N in enumerate(fc.TRAINS):
        lam, _, edge = parabola(fc.LAMS, S[:, wi]); q, U = fc.predict(U_, p, lam, wi)
        out.append(dict(group=grp, fill=fill, train_days=N, **kv, lam=lam, lam_edge=edge, U=U, **fc.score(q, U_, wi)))
    return out


SPECS = {
    "A": [("A", "inverse", {"ti_off": v}) for v in np.round(np.arange(-1.5, 1.51, 0.1), 2)],
    "B": [("B", "inverse", {"tr_off": v}) for v in np.round(np.arange(-3, 3.01, 0.2), 2)],
    "C": [("C", "inverse", {"tr_gain": g}) for g in GAINS],
    "D": [("D", "inverse", {"ti_gain": g}) for g in GAINS],
    "E": [("E", "inverse", {"tr_gain": g, "tr_shift": s}) for g in GAINS for s in np.arange(-90, 1, 15.)],
    "F": [("F", "inverse", {"tr_gain": g, "tr_off": o}) for g in GAINS for o in [-1.0, -0.5, 0.0, 0.5, 1.0]],
    "G": [("G", f, kv) for f in ["inverse", "linear", "prevday", "const"] for kv in [{}, {"tr_shift": -40.0}]],
}

if __name__ == "__main__":
    fc.prep(); FILLS.update(fills())
    TREF = float(np.mean(ep.data(U_)[0][ep.data(U_)[3][0]]))
    groups = sys.argv[1:] or list(SPECS)
    for gname in groups:
        with Pool(4) as pool:
            R = pool.map(ev, SPECS[gname], chunksize=1)
        T = pd.DataFrame([r for rr in R for r in rr]); T.to_csv(OUT / f"{gname}.csv", index=False)
        rows = []
        for (f, N), g in T.groupby(["fill", "train_days"]):
            bt = g.loc[g.train_rmse.idxmin()]; bo = g.loc[g.test_rmse.idxmin()]
            rows.append(dict(group=gname, fill=f, train_days=N, pick=" ".join(f"{c}={bt[c]:g}" for c in ep.DEF if c in g and c != "gain_ref"),
                             lam=bt.lam, U=bt.U, train=bt.train_rmse, test=bt.test_rmse, test_1h=bt.test_rmse_1h, bias=bt.test_bias, best_test=bo.test_rmse))
        S = pd.DataFrame(rows); S.to_csv(OUT / f"{gname}_best.csv", index=False)
        pd.set_option("display.width", 250); print(S.round(4).to_string(index=False), flush=True)
