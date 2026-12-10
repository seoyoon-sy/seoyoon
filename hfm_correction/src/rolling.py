"""롤링 검증 (방법 점검용): 학습 창을 하루씩 밀면서 (3일, 7일) 매번 처음부터 다시 맞추고, 창 밖 날짜에서 열류가 맞는지 본다.
경우:
  hfm       보정 없음, U = 창 안 Σq / Σ(Ti-To) (λ 는 그 U 에 맞춤)
  lam       λ 만 맞춤
  tr_shift  λ + 복사온도 시간 이동 (호실별 값 고정: 607 -90, 606 -75, 501 -45분)
  tr_resel  λ + 복사온도 시간 이동을 창마다 다시 고름 (-150..0, 15분 간격) — 방법 자체가 매번 같은 답을 주는지
  damp      λ + 복사온도 이동 + 복도 복사온도 완화 c = 0.14 (501호만, 기준온도 = 창 안 복도 평균)
λ: 넓은 격자 31점 SSE (모든 창을 시뮬레이션 한 번으로) → 최소 주변 3점 포물선. 고른 λ 로 다시 계산해 평가.
초기 모드: 창 시작이 2일 미만일 때만 맞춤 (그 뒤엔 이미 사라짐). 평가 = 창 밖 & 2일째 이후."""
import sys, os; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from multiprocessing import Pool
import explore_params as ep, final_compare as fc, tro_damp as td, tsi_check as tc
from calibrate_cap import parabola
OUT = fc.OUT; NS = [3, 7]; SH = np.arange(-150, 1, 15.); HCI = float(os.environ.get("HCI", 1.7)); C501 = 0.14 if HCI == 1.7 else 0.16
SUF = "" if HCI == 1.7 and not os.environ.get("TSI") else f"_hci{HCI:g}"   # 실내 대류계수 (환경변수 HCI), 결과 파일 꼬리표


def windows(u):
    qm, m = ep.data(u)[2], ep.data(u)[5]; day = np.arange(len(qm)) / 1440; D = int(np.floor(day[-1] + 1e-6)); W = []
    for N in NS:
        for s in range(0, D - N + 1):
            inw = (day >= s) & (day < s + N); W.append((N, s, m & inw, m & ~inw & (day >= 2)))
    return W, day


def lgrid(u):
    l0 = float(td.S0[(td.S0.unit == u) & (td.S0.train_days == 3) & (td.S0.case == "tr_shift")].lam.iloc[0]); return np.round(np.linspace(l0 * .5, l0 * 1.7, 31), 5)


def P(u, shift, c=0.0, ref=0.0):
    p = {**ep.DEF, "tr_shift": float(shift), "hci": HCI}
    if c: p.update(tro_damp=c, tro_ref=ref)
    return p


def fitm(q0, X, qm, tr, s):
    return ep.fitw(q0, X if s < 2 else X * 0, qm, tr)


def sse_job(a):
    u, p, lam, only = a; q0, X, U = ep.sim(u, p, lam); qm = ep.data(u)[2]; W, _ = windows(u)
    return U, [fitm(q0, X, qm, tr, s)[1] if (only is None or only == i) else np.nan for i, (N, s, tr, ev) in enumerate(W)]


def pred_job(a):
    u, case, p, lam, i = a; qm = ep.data(u)[2]; W, day = windows(u); N, s, tr, ev = W[i]
    q0, X, U = ep.sim(u, p, lam); b = ep.LAST; L = ep.build(p, lam); tau, V = tc.w.modes(L, b["hi_tot"].mean(), b["ho_tot"].mean()); z = np.zeros(len(q0))
    MT = np.column_stack([tc.w.simulate(L, z, z, rad="linear", hrb=b["hri"].mean() / p["eps_i"], T_init=V[:, j], hci=p["hci"], hco=p["hco"], eps_i=p["eps_i"])["Tsi"] for j in (0, 1)])
    Xf = X if s < 2 else X * 0; x = np.linalg.lstsq(Xf[tr], (qm - q0)[tr], rcond=None)[0]; q = q0 + Xf @ x; T = b["Tsi"] + (MT if s < 2 else MT * 0) @ x; r = q - qm
    rt = T - ep.tsi(u)
    rm = lambda w: float(np.sqrt(np.mean(r[w] ** 2))) if w.any() else np.nan
    m = ep.data(u)[5]; row = dict(unit=u, N=N, s=s, case=case, shift=p["tr_shift"], c=p.get("tro_damp", 0.0), lam=lam, U=U, train=rm(tr), outside=rm(ev),
                                  after=rm(ev & (day >= s + N)), before=rm(ev & (day < s)),
                                  tsi_train=float(np.sqrt(np.mean(rt[tr] ** 2))), tsi_outside=float(np.sqrt(np.mean(rt[ev] ** 2))), tsi_bias_outside=float(np.mean(rt[ev])))
    dl = [dict(unit=u, N=N, s=s, case=case, day=int(k), rmse=rm(m & (day >= k) & (day < k + 1)), bias=float(np.mean(r[m & (day >= k) & (day < k + 1)])) if (m & (day >= k) & (day < k + 1)).any() else np.nan)
          for k in range(int(day[-1]) + 1)]
    q30 = pd.Series(np.where(m, q, np.nan)).groupby(np.arange(len(q)) // 30).mean().values
    return row, dl, q30


if __name__ == "__main__":
    fc.prep(); rows, daily, Q = [], [], {}
    with Pool(4) as pool:
        for u in ep.UNITS:
            W, day = windows(u); L = lgrid(u); Ti, To, qm = ep.data(u)[:3]
            sh0 = td.P(u, 0.0)["tr_shift"]
            # λ 격자 SSE: 복사온도 이동 값마다 (0 = 보정 없음 = lam 경우)
            res = pool.map(sse_job, [(u, P(u, sh), l, None) for sh in SH for l in L])
            S = {sh: np.array([res[j * len(L) + k][1] for k in range(len(L))]) for j, sh in enumerate(SH)}   # S[sh][λ, 창]
            if HCI != 1.7: sh0 = float(min(SH, key=lambda sh: parabola(L, S[sh][:, 0])[1])); print(u, "hci", HCI, "고정 이동값 (첫 3일 창으로 고름)", sh0, flush=True)
            Ug = np.array([res[list(SH).index(0.0) * len(L) + k][0] for k in range(len(L))])
            jobs = []
            for i, (N, s, tr, ev) in enumerate(W):
                Ua = qm[tr].sum() / (Ti - To)[tr].sum(); lh = float(np.interp(Ua, Ug[::-1], L[::-1]) if Ug[0] > Ug[-1] else np.interp(Ua, Ug, L))
                jobs.append((u, "hfm", P(u, 0.0), lh, i))
                lam0 = parabola(L, S[0.0][:, i])[0]; jobs.append((u, "lam", P(u, 0.0), lam0, i))
                lam1 = parabola(L, S[sh0][:, i])[0]; jobs.append((u, "tr_shift", P(u, sh0), lam1, i))
                best = min(SH, key=lambda sh: parabola(L, S[sh][:, i])[1]); jobs.append((u, "tr_resel", P(u, best), parabola(L, S[best][:, i])[0], i))
            if u == "501":
                for i, (N, s, tr, ev) in enumerate(W):
                    p = P(u, sh0, C501, float(To[tr].mean())); sc = pool.map(sse_job, [(u, p, l, i) for l in L])
                    jobs.append((u, "damp", p, parabola(L, np.array([x[1][i] for x in sc]))[0], i))
            for row, dl, q30 in pool.map(pred_job, jobs):
                rows.append(row); daily += dl; Q[f"{u}_{row['N']}_{row['s']}_{row['case']}"] = q30
            pd.DataFrame(rows).to_csv(OUT / f"rolling{SUF}.csv", index=False); pd.DataFrame(daily).to_csv(OUT / f"rolling_daily{SUF}.csv", index=False)
            print(u, "done", flush=True)
    np.savez_compressed(OUT / f"rolling_q30{SUF}.npz", **Q)
    R = pd.DataFrame(rows); pd.set_option("display.width", 250)
    print(R.groupby(["unit", "N", "case"])[["U", "train", "outside", "after", "tsi_outside", "tsi_bias_outside"]].agg(["mean", "std"]).round(3).to_string())
