"""격자 수렴 최종 정리 (CLAUDE.md 8.83). 중첩 격자 N0 ~ N3(칸을 2^k 등분, 출력 위치는 모든 단계에서 같은 물리 위치, 8.80).
케이스: TRY3 구성, 결로 방지 판 열전도율 1.6(강함), 0.04(중간), 0.0001(약함). 방식: 2D, 3D 버리기 없음(물리 해), 3D 버리기 1e-4(VOLTRA 설정).
지표(정상상태): (1) 실제 날씨 첫 시각 정상상태 표면온도 12위치(0 ~ 526 mm)와 ΔTs(526 - 0 mm), (2) TRISCO 조건(실내 20, 실외 -3.7 ℃, hrb 5.1) 방별 열류와 Ψ.
시간: 모델 생성 + 계산 초. 결과는 단계마다 results/mesh_final/raw.pkl 에 쌓인다(중간에 끊겨도 이어서 계산).
사용: python examples/mesh_final.py        요약: python examples/mesh_final_report.py"""
import os, sys, time, pickle
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "examples"))
import numpy as np
from multiprocessing import Pool
from hbcalc import Boundary, Solver
from hbcalc.solver3d import Solver3D
from make_mesh_study_nested import model as nested_model, OFF
OUT = os.path.join(ROOT, "results", "mesh_final"); os.makedirs(OUT, exist_ok=True); RAW = os.path.join(OUT, "raw.pkl")
CASES = {"강함": 1.6, "중간": 0.04, "약함": 0.0001}
LEVELS = ("N0", "N1", "N2", "N3")
METHODS = ("2D", "3D_cut0", "3D_cut1e-4")
LAYERS = [("concrete", 200), ("EPS", 180), ("0.5B cement block", 90), ("gypsum", 10)]
BCF = ("wall_TO.FTE", "Wall_TI.FTE", "Wall_HO.FHT", "Wall_HI.FHT", "Wall_IG2.FSG", "Wall_ID2.FSD")

def make_solver(m, meth):
    if meth == "2D": return Solver(m)
    return Solver3D(m, nz=20, vf_min=0.0 if meth == "3D_cut0" else 1e-4)

def job(a):
    cname, lv, meth = a; x = CASES[cname]; r = int(lv[1])
    t0 = time.time(); m = nested_model(x, r)
    # (1) 실제 날씨 첫 시각 정상상태 (3D 는 확산일사 차단 켬, 정상상태 첫 시각은 일사 0이라 무관)
    bc = Boundary.from_voltra_files(*(os.path.join(ROOT, f) for f in BCF), diffuse_obstruction=(meth != "2D"))
    s = make_solver(m, meth); t_build = time.time() - t0
    s.run(bc, nsteps=1); Ts = np.array([s.series(f"surf_{o:g}")[0] for o in OFF])
    # (2) TRISCO 조건 정상상태 Ψ (hrb 5.1, 방별 대류 1.42 / 1.415, 실외 16.03)
    m.hrb = 5.1
    outd = [z for z in m.zones if m.zones[z].kind == "outdoor"][0]; ind = sorted(z for z in m.zones if m.zones[z].kind == "indoor")
    Ti, Te, ho = 20.0, -3.7, 16.03
    bz = Boundary(np.array([Ti]), np.array([Ti]), np.array([1.0]), np.array([1.0]),
                  zone_values={outd: (np.array([Te]), np.array([ho])), ind[0]: (np.array([Ti]), np.array([1.42])), ind[-1]: (np.array([Ti]), np.array([1.415]))})
    s2 = make_solver(m, meth); s2.run(bz, nsteps=1); F = s2.zone_flows_into_out()
    phis = [float(F[z][0][0] - F[z][1][0]) for z in ind]
    lam = {v.name: v.lam for v in m.materials.values()}
    R = 1 / (1.415 + 0.9 * 5.1) + 1 / (ho + 0.9 * 5.1) + sum(t / 1000 / lam[n] for n, t in LAYERS)
    phi2d = (Ti - Te) * m.xe[-1] * m.zt / R
    psi = (sum(phis) - phi2d) / (Ti - Te)
    n2d = Solver(m).N if meth != "2D" else s.N
    return a, dict(Ts=Ts, phis=phis, psi=psi, nodes2d=n2d, nodes=getattr(s, "n_nodes", s.N), cells=m.shape, sec=time.time() - t0, build=t_build)

if __name__ == "__main__":
    res = pickle.load(open(RAW, "rb")) if os.path.exists(RAW) else {}
    light = [(c, l, mt) for mt in METHODS for l in LEVELS for c in CASES if not (mt != "2D" and l == "N3")]
    heavy = [(c, "N3", mt) for mt in METHODS[1:] for c in CASES]
    for group, npar in ((light, 3), (heavy, 1)):
        todo = [a for a in group if a not in res]
        if not todo: continue
        with Pool(npar) as p:
            for a, r in p.imap_unordered(job, todo):
                res[a] = r; pickle.dump(res, open(RAW, "wb"))
                print(a, f"노드 {r['nodes']:,}", f"{r['sec']:.0f}s", f"0mm {r['Ts'][0]:.4f} 526mm {r['Ts'][-1]:.4f} Ψ {r['psi']:.4f}", flush=True)
    print("끝")
