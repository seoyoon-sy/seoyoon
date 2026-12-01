"""균일 10 mm 744시간: VOLTRA 대 hbcalc (CLAUDE.md 8.84).
계산 단계(기본): U10_X1.6, U10_X0.0001 을 3D(VOLTRA 설정)와 2D로 744시간 계산해 results/mesh_independence/u10_744h_raw.pkl 에 저장(병렬 4).
비교 단계(report 인자): VOLTRA 리포트와 같은 시각만 써서 야간 12위치 오차를 내고, 같은 물리 케이스의 손격자 결과(3D 캐시)와 나란히 적는다.
사용: python examples/compare_uniform_mesh_744h.py ; python examples/compare_uniform_mesh_744h.py report"""
import os, sys, pickle, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
POS = (0, 10, 20, 30, 40, 50, 70, 100, 150, 200, 300, 500)
CASES = (1.6, 0.0001)
RAW = os.path.join(ROOT, "results", "mesh_independence", "u10_744h_raw.pkl")
BCF = ("wall_TO.FTE", "Wall_TI.FTE", "Wall_HO.FHT", "Wall_HI.FHT", "Wall_IG2.FSG", "Wall_ID2.FSD")
N = 744

def job(a):
    x, meth = a
    from hbcalc import Boundary, Solver
    from hbcalc.solver3d import Solver3D
    from hbcalc.presets import try3_model, try3_excel_strip_props
    rho, cp = try3_excel_strip_props(x)
    m = try3_model({"EPS": 0.032, "XPS": x}, mesh_mm=10, offsets_mm=POS).with_properties(rho={"XPS": rho}, cp={"XPS": cp})
    t0 = time.time()
    bc = Boundary.from_voltra_files(*(os.path.join(ROOT, f) for f in BCF), diffuse_obstruction=(meth == "3D"))
    if meth == "3D":
        s = Solver3D(m, nz=20); s.run(bc, nsteps=N, store="outputs")
    else:
        s = Solver(m); s.run(bc, nsteps=N)
    M = np.array([s.series(f"surf_{p}")[:N] for p in POS])
    return a, dict(M=M, sec=time.time() - t0)

def night_mask(n):
    h = np.arange(n)
    return ((h % 24 >= 18) | (h % 24 <= 7)) & (h >= 18) & (h <= 30 * 24 + 7)

def stats(e):
    a = np.abs(e)
    return dict(MAE=a.mean(), 최대=a.max(), MAE_0mm=a[0].mean(), 최대_0mm=a[0].max(), 편향_0mm=e[0].mean(), 편향_500mm=e[-1].mean(),
                ΔTs오차=(e[-1] - e[0]).mean(), 초과005=(a > 0.05).mean() * 100)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        from multiprocessing import Pool
        res = pickle.load(open(RAW, "rb")) if os.path.exists(RAW) else {}
        todo = [(x, mt) for x in CASES for mt in ("3D", "2D") if (x, mt) not in res]
        with Pool(4) as p:
            for a, r in p.imap_unordered(job, todo):
                res[a] = r; pickle.dump(res, open(RAW, "wb")); print(a, f"{r['sec']:.0f}s", flush=True)
        print("끝"); sys.exit()
    from hbcalc.voltra_report import read_report
    res = pickle.load(open(RAW, "rb"))
    cache = pickle.load(open(os.path.join(ROOT, "results", "3d", "_abs_cache.pkl"), "rb"))
    rows = []
    for x in CASES:
        _, A = read_report(os.path.join(ROOT, "voltra_results", "mesh_study_uniform_744h", f"U10_X{x:g}_744h.txt"))
        V = A[:N, 7:31][:, 0::2].T; n = V.shape[1]
        msk = night_mask(N)[:n]
        for meth in ("3D", "2D"):
            if (x, meth) not in res: continue
            e = (res[(x, meth)]["M"][:, :n] - V)[:, msk]
            rows.append(dict(케이스=f"결로 방지 {x:g}", 격자="균일 10 mm", 방식=meth, 시각수=int(msk.sum()), **stats(e)))
        c = cache[("난방", f"결로 방지 단열재 {x:g}")]
        e = (np.array(c["M_surf_0.0"])[:, :n] - np.array(c["V_surf"])[:, :n])[:, msk]
        rows.append(dict(케이스=f"결로 방지 {x:g}", 격자="VOLTRA 손격자", 방식="3D", 시각수=int(msk.sum()), **stats(e)))
    df = pd.DataFrame(rows).round(4)
    out = os.path.join(ROOT, "results", "mesh_independence", "u10_744h_vs_voltra.csv"); df.to_csv(out, index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250); print(df.to_string(index=False))
