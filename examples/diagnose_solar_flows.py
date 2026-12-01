"""일사 처리 진단 (CLAUDE.md 8.85): 변형 A ~ D 비난방 744시간 실외 순열류를 VOLTRA 리포트와 시각별로 비교.
일사 시각 해석(태양 위치를 k, k+0.5, k-0.5 에서 계산)과 실외 열류 정의(흡수 일사 포함, 제외)를 바꿔 본다.
사용: python examples/diagnose_solar_flows.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np
from dataclasses import replace
from hbcalc import Layer, Boundary, Solver, build_tjunction
from hbcalc.presets import try3_spec
from hbcalc.voltra_report import read_report
N = 744; R = lambda *p: os.path.join(ROOT, *p)
L = lambda eps=180: [Layer("concrete", 200), Layer("EPS", eps), Layer("0.5B cement block", 90), Layer("gypsum", 10)]
CASES = {"A_EPS100": dict(layers=L(100)), "B_EPS250": dict(layers=L(250)), "C_partition250": dict(partition_mm=250), "D_strip20": dict(strip_mm=20, strip_extend_mm=120)}

def run(kw, shift):
    b = Boundary.from_voltra_files(*(R(f) for f in ("wall_TO.FTE", "Wall_TI_2.FTE", "Wall_HO.FHT", "Wall_HI.FHT", "Wall_IG2.FSG", "Wall_ID2.FSD")),
                                   solar_shift_h=shift, diffuse_obstruction=True)
    s = Solver(build_tjunction(replace(try3_spec(snap_mm=1), **kw))); s.run(b, nsteps=N)
    q = s.zone_node_flows()[1][:N]                       # 양수 = 구조체에서 실외로 나감 (흡수 일사 포함)
    solabs = (s.solar_irradiance[:N, None] * s.sol_A[1][None, :]).sum(1)
    return q.sum(1), solabs

if __name__ == "__main__":
    h = np.arange(N) % 24
    for k, kw in CASES.items():
        a = read_report(R("voltra_results", f"{k}.txt"))[1]
        V = a[:N, 2] - a[:N, 1]                          # 실외 순유출 W
        print(f"== {k}  VOLTRA 실외 순유출 낮(9~16시) 평균 {V[(h>=9)&(h<=16)].mean():.1f} W, 밤 {V[(h<8)|(h>18)].mean():.1f} W")
        for shift in (0.0, 0.5, -0.5):
            net, sa = run(kw, shift)
            for lab, m in (("흡수일사 포함", net), ("흡수일사 제외", net + sa)):
                e = m - V
                byh = np.array([e[h == i].mean() for i in range(24)])
                mx = np.array([np.abs(e[h == i]).max() for i in range(24)])
                print(f"  태양위치 k{shift:+.1f} {lab}: 전체 MAE {np.abs(e).mean():.2f} 최대 {np.abs(e).max():.1f} W | 시각별 평균오차 "
                      + " ".join(f"{i}:{byh[i]:+.1f}" for i in range(6, 21)) + " | 시각별 최대 " + " ".join(f"{i}:{mx[i]:.0f}" for i in range(7, 19)), flush=True)
