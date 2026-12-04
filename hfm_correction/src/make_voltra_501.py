"""501호 7일(2022-12-21 00:00 ~ 12-27 23:59, 1분 간격) VOLTRA 입력 파일과 1차원 모사 기대값 만들기.
출력: data/voltra/501_7d/ (TI_501.fte, TO_501.fte, HI_501.fht, HO_501.fht, wall_501_7d.vtr, expected_wall1d.csv)
.vtr 은 data/voltra/wall_mesh.vtr 에서 경계조건 파일 이름, 계산 시간(calc), 실외 일사(solz=0), 해 파일 저장(save=0 1)만 바꾼다.
save: 원본 save=1 1 은 스텝마다 .sol/.flx/.sfx 를 저장한다(매뉴얼 B.26). 기존 열교 연구의 .vtr 들은 모두 save=0 1 을 썼다."""
import sys, math
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import wall1d as w
from field_data import load

ROOT = Path(__file__).resolve().parents[1]
SRC_VTR = ROOT / "data/voltra/wall_mesh.vtr"
OUT = ROOT / "data/voltra/501_7d"; OUT.mkdir(parents=True, exist_ok=True)
DT = 60
d = load("501호", "2022-12-21", 7)
n = len(d)
assert (np.diff(d.index.values).astype("timedelta64[s]").astype(int) == DT).all(), "1분 간격이 아닌 곳이 있음"
days = math.ceil(n * DT / 86400)


def write_bc(path, tag, values, fmt_rng, com):
    lines = [f"COM {com}", f"TIM 0 {DT} {n - 1}", f"FMT 7 1 1 {fmt_rng[0]} {fmt_rng[1]}", "DAT 1 37.4 126.97 0",
             f"NFT 86400 2 0.333 100 20 0 {days} 0 1"] + [f"{tag}\t{v:.2f}".rstrip("0").rstrip(".") if False else f"{tag}\t{v:.2f}" for v in values]
    path.write_bytes(("\r\n".join(lines)).encode("ascii"))


t0 = d.index[0].strftime("%Y-%m-%d %H:%M:%S")
write_bc(OUT / "TI_501.fte", "fte", d.Ti.values, (0, 25), f"501 indoor air (Field test data.xlsx), start {t0}, 1 min")
write_bc(OUT / "TO_501.fte", "fte", d.To.values, (-10, 10), f"501 corridor air (Field test data.xlsx), start {t0}, 1 min")
write_bc(OUT / "HI_501.fht", "fht", np.full(n, 1.7), (-10, 10), "interior convective coefficient 1.7")
write_bc(OUT / "HO_501.fht", "fht", np.full(n, 4.2), (-10, 10), "exterior convective coefficient 4.2 (ISO 6946 4+4v, v 0.053)")

# .vtr: 원본에서 필요한 줄만 바꿈
raw = SRC_VTR.read_bytes().decode("latin-1")
lines = raw.split("\r\n")
out, zone = [], None
rep = {"TO_3.fte": "TO_501.fte", "TI_3.fte": "TI_501.fte", "HO_2.fht": "HO_501.fht", "HI_2.fht": "HI_501.fht"}
changed = []
for L in lines:
    k = L.split("=")[0]
    if k == "name":
        zone = L.split("=", 1)[1]
    if k == "calc":
        L2 = f"calc={(n - 1) * DT}"
    elif k == "save":
        L2 = "save=0 1"
    elif k == "solz" and zone == "exterior_zone1":
        L2 = "solz=0"
    elif k == "funn" and L.split("=", 1)[1] in rep:
        L2 = "funn=" + rep[L.split("=", 1)[1]]
    else:
        L2 = L
    if L2 != L:
        changed.append((L, L2))
    out.append(L2)
(OUT / "wall_501_7d.vtr").write_bytes("\r\n".join(out).encode("latin-1"))
for a, b in changed:
    print(f"  {a}  ->  {b}")

# 1차원 모사 기대값 (같은 λ, VOLTRA 격자와 5 mm 격자)
lam = float([L for L in lines if L.startswith("lamb=")][3].split("=")[1])   # 단열재 (네 번째 재료)
lay = w.with_lambda(w.WALL_309, lam)
ra = w.simulate(lay, d.Ti.values, d.To.values, cells=w.VOLTRA_CELLS)
rb = w.simulate(lay, d.Ti.values, d.To.values, dx_max=0.005)
exp = pd.DataFrame({"t": d.index, "time_s": np.arange(n) * DT, "Ti": d.Ti.values, "To": d.To.values, "q_meas": d.q.values,
                    "Tsi_voltragrid": ra["Tsi"], "Tso_voltragrid": ra["Tso"], "q_in_voltragrid": ra["q_in"],
                    "Tsi_5mm": rb["Tsi"], "q_in_5mm": rb["q_in"]})
exp.to_csv(OUT / "expected_wall1d.csv", index=False, float_format="%.5f")
print(f"값 {n}개, calc={(n - 1) * DT}, NFT 일수 {days}, 단열재 λ {lam}")
print(f"1D(VOLTRA 격자) vs 1D(5 mm) q RMSE {np.sqrt(np.mean((ra['q_in'] - rb['q_in']) ** 2)):.4f}")
