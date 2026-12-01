"""태양 위치와 경사면 일사. 수평 전일사 G, 수평 확산일사 D (W/m2) 입력."""
from __future__ import annotations
import numpy as np


def sun_position(n, lat, lon, tz, shift=0.0, day0=1):
    """시간 인덱스 k(0이 1월 1일 0시)의 태양 고도, 방위(남 0, 서 +). 단위 rad.
    shift: 시각 보정(시간). 균시차는 Spencer 근사 대신 Cooper/Whitaker 형식의 간단식을 쓴다."""
    k = np.arange(n) + shift
    dayno = day0 + np.floor((k + 24) / 24) - 1
    clock = np.mod(k, 24)
    B = np.radians(360 / 365 * (dayno - 81))
    eot = 9.87 * np.sin(2 * B) - 7.53 * np.cos(B) - 1.5 * np.sin(B)      # 분
    ts = clock + (lon - 15 * tz) / 15 + eot / 60
    dec = np.radians(23.45 * np.sin(np.radians(360 / 365 * (284 + dayno))))
    ha = np.radians(15 * (ts - 12))
    ph = np.radians(lat)
    alt = np.arcsin(np.clip(np.sin(ph) * np.sin(dec) + np.cos(ph) * np.cos(dec) * np.cos(ha), -1, 1))
    az = np.arctan2(np.sin(ha), np.cos(ha) * np.sin(ph) - np.tan(dec) * np.cos(ph))
    return alt, az


def sky_view_factor(surf_az_deg, tilt_deg, obstacles=(), n=180):
    """등방 하늘에서 장애물(방위min, 방위max, 고도min, 고도max, deg)을 뺀 가시율(0 ~ 1).
    면이 보는 하늘의 입사각 코사인 가중 적분에서 장애물이 가리는 몫을 뺀다. 장애물이 겹치지 않는다고 본다.
    VOLTRA 매뉴얼 D.4: 확산일사는 노드 주변 하늘 가시율(일사 장애물 포함)로 줄인다."""
    if not obstacles:
        return 1.0
    g, t = np.radians(surf_az_deg), np.radians(tilt_deg)
    blocked = 0.0
    for o in obstacles:
        A = np.radians(np.linspace(o[0], o[1], n + 1)); E = np.radians(np.linspace(max(o[2], 0.0), o[3], n + 1))
        Am, Em = (A[1:] + A[:-1]) / 2, (E[1:] + E[:-1]) / 2
        dA, dE = A[1] - A[0], E[1] - E[0]
        AA, EE = np.meshgrid(Am, Em)
        cos_i = np.sin(EE) * np.cos(t) + np.cos(EE) * np.sin(t) * np.cos(AA - g)
        blocked += (np.maximum(cos_i, 0) * np.cos(EE)).sum() * dA * dE
    total = np.pi * (1 + np.cos(t)) / 2
    return float(max(0.0, 1.0 - blocked / total))


def muneer_diffuse_ratio(Gh, Dh, alt, cos_i, sunlit, dayno, tilt_rad):
    """Muneer 비등방 확산 모델: 경사면 확산 / 수평 확산 (VOLTRA 매뉴얼 D.9.2가 쓰는 모델, 각주 9).
    상수는 Muneer 의 유럽 값(CIBSE Guide J): 그늘면과 흐린 하늘의 햇빛면 2b/(pi(3+2b)) = 0.25227,
    맑은 하늘의 햇빛면 0.00263 - 0.712 Kb - 0.6883 Kb^2, Kb = 수평 직달 / 대기권 밖 수평 일사.
    햇빛면(흐리지 않음): TF (1 - Kb) + Kb cos_i / sin(고도). 그 밖: TF."""
    b = tilt_rad
    E0h = 1367.0 * (1 + 0.033 * np.cos(np.radians(360 * dayno / 365))) * np.maximum(np.sin(alt), 1e-3)
    Ibh = np.maximum(Gh - Dh, 0)
    Kb = np.clip(np.where(alt > 0, Ibh / E0h, 0.0), 0, 1)
    geo = np.sin(b) - b * np.cos(b) - np.pi * np.sin(b / 2) ** 2
    overcast = Ibh <= 0
    sun_ok = sunlit & ~overcast
    c = np.where(sun_ok, 0.00263 - 0.712 * Kb - 0.6883 * Kb ** 2, 0.25227)
    TF = np.cos(b / 2) ** 2 + c * geo
    return np.where(sun_ok, TF * (1 - Kb) + Kb * np.maximum(cos_i, 0) / np.maximum(np.sin(alt), 1e-3), TF)


def solar_on_surface(G, D, alt, az, surf_az_deg, tilt_deg, rho_g, obstacles=(), diffuse_obstruction=True,
                     diffuse_model="isotropic", dayno=None):
    """경사면 입사 일사(직달 + 확산 + 지면반사), W/m2.
    surf_az_deg: 면의 방위(남 0, 서 +90, 동 -90). tilt_deg: 90 이면 수직.
    obstacles: [(방위min, 방위max, 고도min, 고도max) deg] 태양이 이 범위에 있으면 직달 차단."""
    a, z = np.degrees(alt), np.degrees(az)
    Gh = np.maximum(G, 0)
    Dh = np.minimum(np.maximum(D, 0), Gh)
    blocked = a <= 0
    for o in obstacles:
        blocked |= (z >= o[0]) & (z <= o[1]) & (a >= o[2]) & (a <= o[3])
    Ib = np.where(blocked, 0.0, (Gh - Dh) / np.maximum(np.sin(alt), 1e-3))
    g, t = np.radians(surf_az_deg), np.radians(tilt_deg)
    cos_i = np.sin(alt) * np.cos(t) + np.cos(alt) * np.sin(t) * np.cos(az - g)
    svf = sky_view_factor(surf_az_deg, tilt_deg, obstacles) if diffuse_obstruction else 1.0
    if diffuse_model == "muneer":
        if dayno is None:
            dayno = 1 + np.arange(len(Gh)) // 24
        Rd = muneer_diffuse_ratio(Gh, Dh, alt, cos_i, (~blocked) & (cos_i > 0), dayno, t)
    else:
        Rd = (1 + np.cos(t)) / 2
    return Ib * np.maximum(cos_i, 0) + Dh * svf * Rd + rho_g * Gh * (1 - np.cos(t)) / 2
