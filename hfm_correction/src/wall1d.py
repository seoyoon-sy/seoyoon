"""1차원 평면 벽체 비정상 열전도 모사 코드 (HFM 보정 연구용).

기존 2D/3D 모사 코드(브랜치 claude/new-session-6eoar9 의 hbcalc)를 읽고, 평면부에 필요한 부분만 1차원으로 옮겼다.
그 브랜치의 코드는 가져오거나 고치지 않는다. 옮긴 규칙과 출처:
  - 노드는 칸 경계(격자선)에 둔다. 칸 전도도 λ/dx, 노드 열용량은 양옆 칸 용량의 절반씩 (hbcalc solver._assemble_conduction 의 1D 형태).
  - 첫 스텝은 정상상태, 이후 Crank-Nicolson (hbcalc solver.run, VOLTRA 매뉴얼 D.6).
  - 표면: 대류 hc (Ta - Ts) + 복사. 평면 벽은 다른 표면을 보지 않으므로(형상계수 0) 복사는 전부 '먼 곳'(복사온도 Tr)과 교환한다.
    선형: hbcalc radiation.grey_network 에서 요소 하나, 먼 곳 시야 1 인 경우 = eps * hrb * (Tr - Ts).
    비선형(VOLTRA linr=0): eps * sigma * ((Tr+273.15)^4 - (Ts+273.15)^4). 매 스텝 직전 표면온도로 계수를 갱신한다.
  - 2D 의 'voltra' 표면 처리(반쪽 면 중점 온도)는 가로로 균일한 평면 벽에서는 노드 온도와 같아서 1D 에서는 필요 없다.

단위: 길이 m, 온도 ℃, 열전도율 W/(m K), 밀도 kg/m3, 비열 J/(kg K), 열류 W/m2, 시간 s.
부호: q_in > 0 은 실내에서 벽으로 들어가는 열 (HFM qi 와 같은 방향).
"""
from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from scipy.linalg import solve_banded

SIGMA = 5.670374419e-8
K0 = 273.15


@dataclass(frozen=True)
class Layer:
    name: str
    d: float      # 두께 m
    lam: float
    rho: float
    cp: float


# LH 관악부흥 309동 침실 복도측 벽체. hfm_correction/data/voltra/wall_mesh.vtr 의 블록과 재료 그대로 (실외 -> 실내).
WALL_309 = [
    Layer("cement mortar", 0.024, 1.4, 2000, 1000),
    Layer("cement brick", 0.090, 0.6, 1700, 1000),
    Layer("GW_insulation board_ 24K", 0.060, 0.092703, 24, 830),
    Layer("cement brick", 0.090, 0.6, 1700, 1000),
    Layer("gypsum board", 0.009, 0.2, 700, 1000),
]
INSULATION = "GW_insulation board_ 24K"


def with_lambda(layers, lam, name=INSULATION):
    return [replace(L, lam=lam) if L.name == name else L for L in layers]


def r_wall(layers):
    """표면 사이 열저항 m2K/W"""
    return sum(L.d / L.lam for L in layers)


def u_value(layers, hi, ho):
    """공기 대 공기 열관류율. hi, ho 는 대류 + 복사 합계 표면 열전달계수."""
    return 1.0 / (1.0 / hi + r_wall(layers) + 1.0 / ho)


# wall_mesh.vtr 의 y 방향 칸 (m), 층별 (실외 -> 실내)
VOLTRA_CELLS = [[0.012, 0.012], [0.02, 0.02, 0.02, 0.02, 0.01], [0.02, 0.02, 0.02],
                [0.02, 0.02, 0.02, 0.02, 0.01], [0.0045, 0.0045]]


def mesh(layers, dx_max=0.005, cells=None):
    """층마다 같은 두께 칸으로 나눈다 (칸 두께 <= dx_max). cells 를 주면 층별 칸 두께 목록 그대로 (예: VOLTRA_CELLS).
    반환: 칸 두께 dx, 칸 전도도 g=λ/dx, 노드 열용량 C (J/m2K)."""
    dx, lam, rc = [], [], []
    for k, L in enumerate(layers):
        if cells is not None:
            c = list(cells[k]); assert abs(sum(c) - L.d) < 1e-9, (L.name, sum(c), L.d)
        else:
            n = max(1, int(np.ceil(L.d / dx_max - 1e-9))); c = [L.d / n] * n
        dx += c; lam += [L.lam] * len(c); rc += [L.rho * L.cp] * len(c)
    dx, lam, rc = map(np.asarray, (dx, lam, rc))
    g = lam / dx
    C = np.zeros(len(dx) + 1)
    C[:-1] += rc * dx / 2; C[1:] += rc * dx / 2
    return dx, g, C


def _arr(x, n):
    x = np.asarray(x, float)
    return np.full(n, float(x)) if x.ndim == 0 else x


def simulate(layers, Ti, To, dt=60.0, hci=1.7, hco=4.2, Tri=None, Tro=None, eps_i=0.9, eps_o=0.9,
             rad="nonlinear", hrb=5.1, dx_max=0.005, q_sol_out=None, return_field=False, T_init=None, cells=None):
    """Ti, To: 실내외 공기온도 시계열(같은 길이, 간격 dt). Tri, Tro: 복사온도(없으면 공기온도, VOLTRA trfu=T01/T02 와 같음).
    hci, hco: 대류계수(스칼라 또는 시계열). rad: 'nonlinear' 또는 'linear'(eps*hrb). q_sol_out: 외표면 흡수 일사 W/m2(선택).
    T_init: 첫 시각의 노드 온도(없으면 첫 시각 경계조건의 정상상태, VOLTRA 와 같음).
    반환 dict: q_in(실내 표면으로 들어가는 열류), q_out(실외 표면에서 나가는 열류), Tsi, Tso, hri, hro(복사 계수)."""
    Ti = np.asarray(Ti, float); To = np.asarray(To, float); n = len(Ti)
    Tri = Ti if Tri is None else _arr(Tri, n); Tro = To if Tro is None else _arr(Tro, n)
    hci, hco = _arr(hci, n), _arr(hco, n)
    qs = np.zeros(n) if q_sol_out is None else _arr(q_sol_out, n)
    dx, g, C = mesh(layers, dx_max, cells)
    N = len(C)
    # 전도 행렬(대칭 삼중대각) 띠 형식: ab[0]=위 대각, ab[1]=대각, ab[2]=아래 대각
    diag = np.zeros(N); diag[:-1] += g; diag[1:] += g
    up = np.r_[0.0, -g]; lo = np.r_[-g, 0.0]

    def hr(Tr, Ts, eps):
        if rad == "linear":
            return eps * hrb
        a, b = Tr + K0, Ts + K0
        return eps * SIGMA * (a * a + b * b) * (a + b)

    def Kmul(T, Ho, Hi):           # (K + H) T
        y = diag * T; y[:-1] += up[1:] * T[1:]; y[1:] += lo[:-1] * T[:-1]
        y[0] += Ho * T[0]; y[-1] += Hi * T[-1]
        return y

    def band(a, Ho, Hi):           # a*C + 0.5*(K+H) 를 띠 형식으로 (a 는 1/dt) ; 정상상태는 a=0, 계수 1
        ab = np.zeros((3, N)); f = 1.0 if a == 0 else 0.5
        ab[0] = f * up; ab[1] = a * C + f * diag; ab[2] = f * lo
        ab[1, 0] += f * Ho; ab[1, -1] += f * Hi
        return ab

    # 첫 스텝: 정상상태 (비선형이면 복사계수 반복) 또는 주어진 초기 온도
    Tso, Tsi = To[0], Ti[0]
    for _ in range(0 if T_init is not None else 50):
        ho_r, hi_r = hr(Tro[0], Tso, eps_o), hr(Tri[0], Tsi, eps_i)
        Ho, Hi = hco[0] + ho_r, hci[0] + hi_r
        b = np.zeros(N); b[0] = hco[0] * To[0] + ho_r * Tro[0] + qs[0]; b[-1] = hci[0] * Ti[0] + hi_r * Tri[0]
        T = solve_banded((1, 1), band(0, Ho, Hi), b)
        if abs(T[0] - Tso) < 1e-10 and abs(T[-1] - Tsi) < 1e-10:
            break
        Tso, Tsi = T[0], T[-1]
    if T_init is not None:
        T = np.asarray(T_init, float).copy()
        ho_r, hi_r = hr(Tro[0], T[0], eps_o), hr(Tri[0], T[-1], eps_i)
        Ho, Hi = hco[0] + ho_r, hci[0] + hi_r
        b = np.zeros(N); b[0] = hco[0] * To[0] + ho_r * Tro[0] + qs[0]; b[-1] = hci[0] * Ti[0] + hi_r * Tri[0]
    out_q_in = np.empty(n); out_q_out = np.empty(n); Tsi_s = np.empty(n); Tso_s = np.empty(n)
    hri_s = np.empty(n); hro_s = np.empty(n)
    field = np.empty((n, N)) if return_field else None

    def record(k, T, hi_r, ho_r):
        out_q_in[k] = hci[k] * (Ti[k] - T[-1]) + hi_r * (Tri[k] - T[-1])
        out_q_out[k] = hco[k] * (T[0] - To[k]) + ho_r * (T[0] - Tro[k]) - qs[k]
        Tsi_s[k], Tso_s[k], hri_s[k], hro_s[k] = T[-1], T[0], hi_r, ho_r
        if return_field:
            field[k] = T

    record(0, T, hi_r, ho_r)
    bprev = b; Hoprev, Hiprev = Ho, Hi
    a = 1.0 / dt
    for k in range(1, n):
        ho_r, hi_r = hr(Tro[k], T[0], eps_o), hr(Tri[k], T[-1], eps_i)     # 직전 표면온도로 복사계수 갱신
        Ho, Hi = hco[k] + ho_r, hci[k] + hi_r
        bk = np.zeros(N); bk[0] = hco[k] * To[k] + ho_r * Tro[k] + qs[k]; bk[-1] = hci[k] * Ti[k] + hi_r * Tri[k]
        rhs = a * C * T - 0.5 * Kmul(T, Hoprev, Hiprev) + 0.5 * (bprev + bk)
        T = solve_banded((1, 1), band(a, Ho, Hi), rhs)
        record(k, T, hi_r, ho_r)
        bprev, Hoprev, Hiprev = bk, Ho, Hi
    res = dict(q_in=out_q_in, q_out=out_q_out, Tsi=Tsi_s, Tso=Tso_s, hri=hri_s, hro=hro_s,
               hi_tot=hci + hri_s, ho_tot=hco + hro_s)
    if return_field:
        res["T"] = field; res["x"] = np.r_[0.0, np.cumsum(dx)]
    return res


def modes(layers, hi, ho, dx_max=0.005):
    """벽체 고유 모드. 반환: 시간상수 tau (s, 느린 순), 모드 모양 V (노드 x 모드, 노드 온도 단위).
    초기 온도 분포의 오차는 이 모드들의 합으로 나뉘고 각각 exp(-t/tau) 로 줄어든다."""
    dx, g, C = mesh(layers, dx_max)
    N = len(C)
    K = np.zeros((N, N))
    for i, gi in enumerate(g):
        K[i, i] += gi; K[i + 1, i + 1] += gi; K[i, i + 1] -= gi; K[i + 1, i] -= gi
    K[0, 0] += ho; K[-1, -1] += hi
    s = 1 / np.sqrt(C)
    ev, U = np.linalg.eigh(s[:, None] * K * s[None, :])
    V = s[:, None] * U
    V = V / np.abs(V).max(0)            # 모드마다 최대 온도 1 K
    return 1.0 / ev, V


def slowest_time_constant(layers, hi, ho, dx_max=0.005):
    """벽체의 가장 느린 시간상수 (s). 초기 조건 오차는 대략 exp(-t/tau) 로 줄어든다."""
    dx, g, C = mesh(layers, dx_max)
    N = len(C)
    K = np.zeros((N, N))
    for i, gi in enumerate(g):
        K[i, i] += gi; K[i + 1, i + 1] += gi; K[i, i + 1] -= gi; K[i + 1, i] -= gi
    K[0, 0] += ho; K[-1, -1] += hi
    s = 1 / np.sqrt(C)
    ev = np.linalg.eigvalsh(s[:, None] * K * s[None, :])
    return 1.0 / ev.min()
