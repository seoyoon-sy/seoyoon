"""744시간 과도 계산 기준 격자 수렴 (CLAUDE.md 8.88). 중첩 격자 N0 ~ N3(8.80), TRY3, 결로 방지 판 1.6 / 0.04 / 0.0001, 난방 20 ℃.
방식: 2D(N0 ~ N3), 3D VOLTRA 설정(형상계수 버리기 1e-4, N0 ~ N2), 3D 버리기 없음(물리 해, N0 ~ N2). 모두 확산일사 차단 켬(같은 경계조건).
저장: results/mesh_transient/raw.pkl {(판, 단계, 방식): dict(S=표면 12위치 x 744, B=석고뒤, F={영역: 순열류 744}, sec)}
사용: python examples/mesh_transient.py [병렬 수, 기본 2]"""
import os, sys, pickle, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "examples"))
import numpy as np
N = 744
RAW = os.path.join(ROOT, "results", "mesh_transient", "raw.pkl")
BCF = ("wall_TO.FTE", "Wall_TI.FTE", "Wall_HO.FHT", "Wall_HI.FHT", "Wall_IG2.FSG", "Wall_ID2.FSD")
PLATES = (1.6, 0.04, 0.0001)
JOBS = ([(x, f"N{r}", "2D") for r in (0, 1, 2, 3) for x in PLATES]
        + [(x, f"N{r}", v) for r in (0, 1, 2) for v in ("3D_cut1e-4", "3D_cut0") for x in PLATES])

def job(a):
    x, lv, meth = a
    from hbcalc import Boundary, Solver
    from hbcalc.solver3d import Solver3D
    from make_mesh_study_nested import model, OFF
    m = model(x, int(lv[1]))
    bc = Boundary.from_voltra_files(*(os.path.join(ROOT, f) for f in BCF), diffuse_obstruction=True)
    t = time.time()
    if meth == "2D":
        s = Solver(m); s.run(bc, nsteps=N)
    else:
        s = Solver3D(m, nz=20, vf_min=1e-4 if meth == "3D_cut1e-4" else 0.0); s.run(bc, nsteps=N, store="all")
    sec = time.time() - t
    F = {z: (a_ - b_)[:N] for z, (a_, b_) in s.zone_flows_into_out().items()}
    S = np.array([s.series(f"surf_{o:g}")[:N] for o in OFF]); B = np.array([s.series(f"back_{o:g}")[:N] for o in OFF])
    return a, dict(S=S, B=B, F=F, sec=sec)

if __name__ == "__main__":
    from multiprocessing import Pool
    os.makedirs(os.path.dirname(RAW), exist_ok=True)
    res = pickle.load(open(RAW, "rb")) if os.path.exists(RAW) else {}
    todo = [j for j in JOBS if j not in res]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2, maxtasksperchild=1) as p:
        for a, r in p.imap_unordered(job, todo):
            res[a] = r; pickle.dump(res, open(RAW, "wb")); print(a, f"{r['sec']:.0f}s", flush=True)
    print("끝")
