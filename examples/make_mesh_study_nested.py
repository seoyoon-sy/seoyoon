"""중첩 격자 수렴 시험 입력 (CLAUDE.md 8.80). 이전 L0 ~ L3(8.68, 8.72)는 출력 위치(0, 5, 10, 20 ... mm)마다 격자선을 끼워 넣어
단계마다 칸이 고르게 줄지 않았다. 여기서는
  - 기본 격자 N0: 좌우 대칭, 접합부 최소 칸 10 mm, 최대 100 mm, 외벽 층 40 mm 이하, 정수 mm, 출력 위치용 격자선 없음
  - N1 ~ N3: N0 의 모든 칸을 2, 4, 8 등분 (중첩: N0 노드는 모든 단계에 그대로 있다)
  - 출력 노드: N0 노드 중 12개(접합부 면에서 0, 10, 22, 38, 58, 82, 113, 151, 198, 258, 333, 526 mm). 모든 단계에서 같은 물리 위치
  - z: 50 mm x 20 (모든 단계 같음. z 는 세분하지 않음)
TRY3 구성, 결로 방지 판 1.6(강함, 판 물성 콘크리트와 같음)과 0.0001(약함, 밀도 25, 비열 1300), 정상상태 calc 3600, 난방 20 ℃.
VOLTRA 입력은 voltra_inputs/mesh_study_nested/, hbcalc 기대값(첫 스텝 정상상태 표면 12위치, 열류) expected_hbcalc_steady.csv.
기대값: 2D(voltra 방식, 확산일사 차단 끔: 정상상태 t=0 은 일사 없음), 3D nz=20 형상계수 버리기 1e-4(VOLTRA 설정), 3D 버리기 없음(물리 해).
사용: python examples/make_mesh_study_nested.py [단계 목록, 기본 N0,N1,N2] [3d 여부 1/0] [판 열전도율 목록, 기본 1.6,0.0001]
중간 케이스(판 0.04, 밀도 25 비열 1300) 추가(2026-12-02): python examples/make_mesh_study_nested.py N0,N1,N2,N3 1 0.04"""
import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
from hbcalc import Boundary, Solver
from hbcalc.solver3d import Solver3D
from hbcalc.presets import try3_model, try3_excel_strip_props
from hbcalc.write_vtr import write_vtr
OFF = (0, 10, 22, 38, 58, 82, 113, 151, 198, 258, 333, 526)
VOUT = os.path.join(ROOT, "voltra_inputs", "mesh_study_nested"); os.makedirs(VOUT, exist_ok=True)
BCF = ("wall_TO.FTE", "Wall_TI.FTE", "Wall_HO.FHT", "Wall_HI.FHT", "Wall_IG2.FSG", "Wall_ID2.FSD")

def model(x, r):
    rho, cp = try3_excel_strip_props(x)
    m = try3_model({"EPS": 0.032, "XPS": x}, h_min_mm=10, h_max_mm=100, h_layer_mm=40, symmetric_mesh=True, snap_mm=1,
                   output_lines=False, refine=r, offsets_mm=OFF)
    assert m.meta["offsets_mm"] == tuple(float(o) for o in OFF)
    return m.with_properties(rho={"XPS": rho}, cp={"XPS": cp})

def flows(s):
    F = s.zone_flows_into_out()
    return {z: F[z][0][0] - F[z][1][0] for z in F}

if __name__ == "__main__":
    levels = (sys.argv[1] if len(sys.argv) > 1 else "N0,N1,N2").split(",")
    do3d = (sys.argv[2] if len(sys.argv) > 2 else "1") == "1"
    plates = tuple(float(v) for v in (sys.argv[3] if len(sys.argv) > 3 else "1.6,0.0001").split(","))
    bc = Boundary.from_voltra_files(*(os.path.join(ROOT, f) for f in BCF), diffuse_obstruction=True)
    csv = os.path.join(VOUT, "expected_hbcalc_steady.csv")
    old = pd.read_csv(csv) if os.path.exists(csv) else pd.DataFrame()
    rows = []
    for x in plates:
        for lv in levels:
            r = int(lv[1]); m = model(x, r); nm = f"MN_X{x:g}_{lv}"
            write_vtr(m, os.path.join(ROOT, "TRY3_Plus_QTest2.vtr"), os.path.join(VOUT, nm + ".vtr"), calc_s=3600, indoor_bc="heating")
            variants = [("2D", lambda: Solver(m))]
            if do3d and r < 3:
                variants += [("3D_cut1e-4", lambda: Solver3D(m, nz=20, vf_min=1e-4)), ("3D_cut0", lambda: Solver3D(m, nz=20, vf_min=0.0))]
            for vn, mk in variants:
                t = time.time(); s = mk(); s.run(bc, nsteps=1); dt = time.time() - t
                row = {"파일": nm, "판": x, "단계": lv, "방식": vn, "칸": f"{m.shape[0]}x{m.shape[1]}", "2D노드": Solver(m).N if vn != "2D" else s.N,
                       "최소칸_mm": round(float(np.diff(m.xe).min() * 1000), 4), "계산초": round(dt, 1)}
                for o in OFF: row[f"표면_{o}mm"] = s.series(f"surf_{o:g}")[0]
                for o in OFF: row[f"석고뒤_{o}mm"] = s.series(f"back_{o:g}")[0]
                for z, q in flows(s).items(): row[f"순열류_영역{z}_W"] = q
                rows.append(row); print(nm, vn, row["2D노드"], f"{dt:.0f}s", f"0mm {row['표면_0mm']:.3f} 526mm {row['표면_526mm']:.3f}", flush=True)
    new = pd.DataFrame(rows)
    if len(old): new = pd.concat([old[~old.set_index(["파일", "방식"]).index.isin(new.set_index(["파일", "방식"]).index)], new])
    new.sort_values(["판", "단계", "방식"], ascending=[False, True, True]).round(5).to_csv(csv, index=False, encoding="utf-8-sig")
