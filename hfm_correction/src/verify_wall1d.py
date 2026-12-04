"""1차원 모사 코드 검증. 실행: python src/verify_wall1d.py [hbcalc 가 있는 폴더]
1) 정상상태 해석해  2) 에너지 수지  3) 격자 수렴  4) 시간 간격  5) 기존 2D 코드(hbcalc planar_model)와 비교  6) 시간상수
입력: 501호 첫 7일(2022-12-21 ~ 12-27) 실측 Ti, To. 결과는 results/verify/ 에 저장."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
from field_data import load

OUT = Path(__file__).resolve().parents[1] / "results/verify"; OUT.mkdir(parents=True, exist_ok=True)
d = load("501호", "2022-12-21", 7)
Ti, To = d.Ti.values, d.To.values
rows = []

# 1) 정상상태: 일정 온도에서 q = U (Ti - To), 선형 복사
n = 200
r = w.simulate(w.WALL_309, np.full(n, 20.0), np.full(n, 0.0), rad="linear")
U = w.u_value(w.WALL_309, 1.7 + 0.9 * 5.1, 4.2 + 0.9 * 5.1)
rows.append(("정상상태 q 상대오차", abs(r["q_in"][-1] / (20 * U) - 1)))
rows.append(("정상상태 q_in - q_out", abs(r["q_in"][-1] - r["q_out"][-1])))

# 2) 에너지 수지: ∫(q_in - q_out) dt = 벽 저장열 변화
r = w.simulate(w.WALL_309, Ti, To, return_field=True)
_, _, C = w.mesh(w.WALL_309)
dE = (r["T"][-1] - r["T"][0]) @ C
qi, qo = r["q_in"], r["q_out"]
inflow = np.sum(0.5 * (qi[1:] + qi[:-1]) - 0.5 * (qo[1:] + qo[:-1])) * 60
rows.append(("에너지 수지 상대오차 (7일)", abs(inflow - dE) / np.sum(np.abs(qi)) / 60))

# 3) 격자 수렴 (비선형 복사, 실측 경계)
ref = w.simulate(w.WALL_309, Ti, To, dx_max=0.000625)["q_in"]
conv = []
for dxm in [0.02, 0.01, 0.005, 0.0025, 0.00125]:
    q = w.simulate(w.WALL_309, Ti, To, dx_max=dxm)["q_in"]
    conv.append((dxm * 1000, np.sqrt(np.mean((q - ref) ** 2)), np.max(np.abs(q - ref)), np.mean(q) - np.mean(ref)))
conv = pd.DataFrame(conv, columns=["dx_max_mm", "rmse", "max_abs", "mean_bias"])
conv.to_csv(OUT / "mesh_convergence.csv", index=False)

# 4) 시간 간격: 1분 자료를 30초로 보간해 비교
t = np.arange(len(Ti)); t2 = np.arange(0, len(Ti) - 1 + 1e-9, 0.5)
q30 = w.simulate(w.WALL_309, np.interp(t2, t, Ti), np.interp(t2, t, To), dt=30)["q_in"][::2]
q60 = w.simulate(w.WALL_309, Ti, To)["q_in"]
rows.append(("시간 간격 60 s vs 30 s RMSE (W/m2)", np.sqrt(np.mean((q60[:len(q30)] - q30) ** 2))))

# 5) 기존 2D 코드와 비교 (선형 복사 hrb 5.1, 같은 칸 나눔)
if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])
    from hbcalc.model import Material
    from hbcalc.planar import planar_model
    from hbcalc.solver import Solver
    from hbcalc.boundary import Boundary
    dxm = 0.005
    mats = {}
    for L in w.WALL_309:
        mats[L.name] = Material(L.name, L.lam, L.rho, L.cp, 0.9, 0.1)
    cells = [max(1, int(np.ceil(L.d / dxm - 1e-9))) for L in w.WALL_309]
    m = planar_model([(L.name, L.d * 1000) for L in w.WALL_309], mats, hrb=5.1, cells=cells, nx=4, width=0.4)
    bc = Boundary(To, Ti, np.full(len(Ti), 4.2), np.full(len(Ti), 1.7), dt=60.0)
    t0 = time.time(); s = Solver(m); s.run(bc); t_hb = time.time() - t0
    Tsi_hb = s.series("surf")
    q_hb = (1.7 + 0.9 * 5.1) * (Ti - Tsi_hb)
    t0 = time.time(); r1 = w.simulate(w.WALL_309, Ti, To, rad="linear", hrb=5.1, dx_max=dxm); t_1d = time.time() - t0
    rows.append(("hbcalc 2D 대비 Tsi 최대 차이 (K)", np.max(np.abs(r1["Tsi"] - Tsi_hb))))
    rows.append(("hbcalc 2D 대비 q 최대 차이 (W/m2)", np.max(np.abs(r1["q_in"] - q_hb))))
    rows.append(("계산 시간 hbcalc 2D (s)", t_hb)); rows.append(("계산 시간 1D (s)", t_1d))

# 6) 시간상수
tau = w.slowest_time_constant(w.WALL_309, 1.7 + 0.9 * 5.1, 4.2 + 0.9 * 5.1)
rows.append(("가장 느린 시간상수 (h)", tau / 3600))
rows.append(("초기오차 1 % 까지 (h) = tau ln100", tau / 3600 * np.log(100)))

res = pd.DataFrame(rows, columns=["항목", "값"])
res.to_csv(OUT / "verify_summary.csv", index=False)
pd.set_option("display.float_format", lambda x: f"{x:.3g}")
print(res.to_string(index=False)); print(); print(conv.to_string(index=False))
