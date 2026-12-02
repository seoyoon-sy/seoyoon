"""내 컴퓨터에서 hbcalc 744시간 계산 시간 재기 (CLAUDE.md 8.90).
중첩 격자 강함(결로 방지 판 1.6) 케이스를 한 건씩 차례로 계산하고 시간을 잰다. 동시에 여러 건을 돌리지 않는다.
사용: python examples/time_mesh_local.py            (2D N0 ~ N2, 3D VOLTRA 설정 N0 ~ N2)
      python examples/time_mesh_local.py N2         (N2만)
결과: results/mesh_transient/local_timing.csv (컴퓨터 정보 포함). 이 파일을 보내 주면 된다."""
import os, sys, time, platform, csv
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "examples"))
from hbcalc import Boundary, Solver
from hbcalc.solver3d import Solver3D
from make_mesh_study_nested import model

BCF = ("wall_TO.FTE", "Wall_TI.FTE", "Wall_HO.FHT", "Wall_HI.FHT", "Wall_IG2.FSG", "Wall_ID2.FSD")
levels = sys.argv[1].split(",") if len(sys.argv) > 1 else ["N0", "N1", "N2"]
out = os.path.join(ROOT, "results", "mesh_transient", "local_timing.csv"); os.makedirs(os.path.dirname(out), exist_ok=True)
info = dict(os=platform.platform(), cpu=platform.processor() or platform.machine(), cores=os.cpu_count(), python=platform.python_version())
print("컴퓨터:", info, flush=True)
rows = []
for meth in ("2D", "3D"):
    for L in levels:
        bc = Boundary.from_voltra_files(*(os.path.join(ROOT, f) for f in BCF), diffuse_obstruction=True)
        t0 = time.time(); m = model(1.6, int(L[1]))
        s = Solver(m) if meth == "2D" else Solver3D(m, nz=20, vf_min=1e-4)
        t1 = time.time()
        s.run(bc, nsteps=744) if meth == "2D" else s.run(bc, nsteps=744, store="all")
        t2 = time.time()
        s0 = s.series("surf_0")[:744]
        r = dict(방식=meth, 단계=L, 준비_초=round(t1 - t0, 1), 계산_초=round(t2 - t1, 1), 합계_초=round(t2 - t0, 1),
                 첫시각_0mm=round(float(s0[0]), 4), **info)
        rows.append(r); print(r["방식"], r["단계"], f"합계 {r['합계_초']} 초 (준비 {r['준비_초']}, 계산 {r['계산_초']})", flush=True)
        with open(out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        del s
print("저장:", out)
