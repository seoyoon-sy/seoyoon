"""실내 온도 Ti 가 빈 구간을 벽 모델로 거꾸로 복원한다 (실측 열류 q 와 복도 온도 To 만 사용, 실측 Tsi 는 확인용으로 남김).
빈 구간의 실내 유효온도 = 기준선(앞뒤 실측 Ti 를 직선으로 이음) + 1시간 매듭 보정 v_k (구간 양 끝에서 0).
열류 응답은 선형: q = q기준 + Σ v_k ψ_k (ψ = 실내 공기+복사 +1 K 계단 응답의 합성곱).
v 는 [빈 구간 시작, 끝 + 12시간] 의 실측 q 에 최소제곱 (2차 차분 벌점으로 매끄럽게). 모델의 상수 어긋남은 구간 앞뒤 하루에서 빼 준다.
검증: Ti 가 실측된 곳을 34시간씩 가리고 복원해서 실측 Ti 와 비교 (비교 방법: 직선 보간, Tsi + 앞 하루 평균 차이).
실행: python src/fill_ti.py    결과: results/fill_ti/"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import fftconvolve
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
import calibrate_full as cf
import calibrate_delta as cd
from calibrate_cap import layers

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "results/fill_ti"; OUT.mkdir(parents=True, exist_ok=True)
GAP = 34 * 60; AFTER = 12 * 60; SIDE = 24 * 60; SMOOTH = [0.1, 1.0, 10.0]
S = pd.read_csv(ROOT / "results/voltra_opt_summary.csv", dtype={"unit": str}).set_index("unit")


def step_response(L, Ti, To):
    b = w.simulate(L, Ti, To); hrb = b["hri"].mean() / 0.9; tau, V = w.modes(L, b["hi_tot"].mean(), b["ho_tot"].mean())
    n = len(Ti); step = np.ones(n); step[0] = 0.0
    return w.simulate(L, step, np.zeros(n), rad="linear", hrb=hrb, T_init=np.zeros(len(V)))["q_in"]


def invert(L, g, Ti, To, qm, ok, a, b, smooth):
    """Ti[a:b] 를 모르는 값으로 보고 복원. ok: 쓸 수 있는 q 표시."""
    n = len(Ti); Tb = Ti.copy(); Tb[a:b] = np.linspace(Ti[a - 1], Ti[b], b - a + 2)[1:-1]
    qb = w.simulate(L, Tb, To)["q_in"]; r = qm - qb
    side = ok.copy(); side[:] = False; side[max(a - SIDE, 0):a] = True; side[b + AFTER:b + AFTER + SIDE] = True; side &= ok
    r = r - np.mean(r[side])                                                    # 모델의 상수 어긋남
    kn = np.arange(a, b + 1, 60)[1:-1]; t = np.arange(n)
    B = np.clip(1 - np.abs(t[:, None] - kn[None, :]) / 60.0, 0, None); B[:a] = 0; B[b:] = 0
    dB = np.diff(np.vstack([np.zeros((1, B.shape[1])), B]), axis=0)
    lo, hi = a, min(b + AFTER + 1440, n)                                        # 합성곱은 이 범위만
    P = np.column_stack([fftconvolve(dB[lo:hi, k], g[:hi - lo])[:hi - lo] for k in range(B.shape[1])])
    m = ok[lo:hi].copy(); m[b + AFTER - lo:] = False
    K = B.shape[1]; D2 = np.diff(np.eye(K), 2, axis=0)
    A = np.vstack([P[m] / np.sqrt(m.sum()), np.sqrt(smooth) * D2])
    v = np.linalg.lstsq(A, np.r_[r[lo:hi][m] / np.sqrt(m.sum()), np.zeros(len(D2))], rcond=None)[0]
    return Tb + B @ v, Tb


def blocks(n, bad):
    """검증용으로 가릴 34시간 구간: 첫 하루 뒤부터, 하루 간격, 실제 빈 구간과 겹치지 않게."""
    out = []
    for a in range(1440 * 2, n - GAP - AFTER - SIDE, 1440):
        if not bad[max(a - SIDE, 0):a + GAP + AFTER + SIDE].any():
            out.append(a)
    return out


if __name__ == "__main__":
    rows, real = [], {}
    for u in ["606", "607", "501"]:
        d, mask = cf.data(u); n = len(d); qm = d.q.values; ok = mask | d.ti_filled.values      # Ti 채운 곳도 q 는 실측
        Ti, To, Tsi = cd.smooth(d.Ti.values), cd.smooth(d.To.values), cd.smooth(d.Tsi.values)
        L = layers(1.0, float(S.loc[u, "lam"]) if u != "606" else 0.0884); g = step_response(L, Ti, To)
        bad = d.ti_filled.values.copy()
        for a in blocks(n, bad):
            b = a + GAP; truth = Ti[a:b]
            lin = np.linspace(Ti[a - 1], Ti[b], b - a + 2)[1:-1]
            off = np.mean((Ti - Tsi)[a - 1440:a]); tsi = Tsi[a:b] + off
            row = dict(unit=u, start=d.index[a].strftime("%m/%d %H:%M"), 직선=np.sqrt(np.mean((lin - truth) ** 2)),
                       표면온도_더하기_차이=np.sqrt(np.mean((tsi - truth) ** 2)))
            for s in SMOOTH:
                est, _ = invert(L, g, Ti, To, qm, ok, a, b, s); row[f"모델역산_{s:g}"] = np.sqrt(np.mean((est[a:b] - truth) ** 2))
            rows.append(row); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        if bad.any():
            i = np.where(bad)[0]; a, b = i[0], i[-1] + 1
            Ti0 = Ti.copy(); Ti0[a:b] = np.nan; Ti0 = pd.Series(Ti0).interpolate().values             # 기준선용
            est, base = invert(L, g, Ti0, To, qm, ok, a, b, 1.0)
            real[u] = pd.DataFrame({"t": d.index[a - 1440:b + 1440], "Ti_meas_or_filled": d.Ti.values[a - 1440:b + 1440],
                                    "Tsi_plus_1p5": (Tsi + 1.5)[a - 1440:b + 1440], "Ti_model_inverse": est[a - 1440:b + 1440],
                                    "filled": bad[a - 1440:b + 1440].astype(int)})
            real[u].to_csv(OUT / f"{u}_gap_inverse.csv", index=False)
    R = pd.DataFrame(rows); R.to_csv(OUT / "blocks.csv", index=False)
    pd.set_option("display.width", 200)
    print(R.drop(columns="start").groupby("unit").agg(["mean", "max"]).round(3).to_string())
