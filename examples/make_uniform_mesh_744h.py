"""균일 10 mm 격자 744시간 VOLTRA 시험 입력 (CLAUDE.md 8.84).
질문: 같은 격자를 쓰면 744시간 시계열도 VOLTRA와 맞는가, 균일 격자에서 더 잘 맞는가.
대조군: 같은 물리 케이스(TRY3, EPS 0.032, 결로 방지 판 1.6과 0.0001, 난방 20 도)의 VOLTRA 손격자 744시간 결과는 이미 있다(엑셀 시트).
출력: voltra_inputs/mesh_study_uniform_744h/U10_X{1.6,0.0001}_744h.vtr (calc 744시간, 출력 위치 0, 10, 20, 30, 40, 50, 70, 100, 150, 200, 300, 500 mm)
사용: python examples/make_uniform_mesh_744h.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from hbcalc.presets import try3_model, try3_excel_strip_props
from hbcalc.write_vtr import write_vtr
from hbcalc.compat_voltra import model_from_vtr
import numpy as np
OUT = os.path.join(ROOT, "voltra_inputs", "mesh_study_uniform_744h"); os.makedirs(OUT, exist_ok=True)
POS = (0, 10, 20, 30, 40, 50, 70, 100, 150, 200, 300, 500)
for x in (1.6, 0.0001):
    rho, cp = try3_excel_strip_props(x)
    m = try3_model({"EPS": 0.032, "XPS": x}, mesh_mm=10, offsets_mm=POS).with_properties(rho={"XPS": rho}, cp={"XPS": cp})
    p = os.path.join(OUT, f"U10_X{x:g}_744h.vtr")
    write_vtr(m, os.path.join(ROOT, "TRY3_Plus_QTest2.vtr"), p, calc_s=744 * 3600, indoor_bc="heating")
    r = model_from_vtr(p)
    nm = lambda mod: np.vectorize(lambda c: mod.materials[c].name if c > 0 else "BC")(mod.cid)
    assert np.allclose(r.xe, m.xe) and np.allclose(r.ye, m.ye) and (nm(r) == nm(m)).all()
    print(os.path.basename(p), f"{m.shape[0]}x{m.shape[1]}", "재읽기 일치")
