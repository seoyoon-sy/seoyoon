"""2월 실내 대류계수(Wall_HI) 만들기. 규칙은 외기조건_2월_PREREG.txt (2026-12-21 추가) 참고.
1월 h -> Ti - Tsi 역산 -> 외기(와 일사) 지수평균으로 1월에서 맞춤 -> 2월에 적용.
사용: python 2월_실내대류계수_만들기.py 1월HI.FHT 1월외기.FTE 1월FSG 2월외기.FTE 2월FSG 출력.FHT
"""
import sys, numpy as np
hiJ, toJ, gJ, toF, gF, out = sys.argv[1:7]
rd = lambda f, k: np.array([float(l.split()[1]) for l in open(f, errors='ignore') if l.split() and l.split()[0] == k])
h = rd(hiJ, 'FHT')[:744]; To = np.r_[rd(toJ, 'FTE')[:744], rd(toF, 'FTE')[:672]]; G = np.r_[rd(gJ, 'FSG')[:744], rd(gF, 'FSG')[:672]]
dT = np.round((h / 1.31) ** 3, 2)
def ema(x, tau):
    a = np.exp(-1 / tau); e = np.zeros(len(x)); e[0] = x[0]
    for t in range(1, len(x)): e[t] = a * e[t - 1] + (1 - a) * x[t]
    return e
m = np.arange(20, 744); best = None
for tau in range(4, 73, 2):
    for sol in (0,):  # 일사 항 제외 (2026-12-21 수정: 1월 맞춤에서 부호가 물리와 반대(+), RMSE 개선 0.0001뿐)
        X = np.c_[np.ones(len(To)), 20 - ema(To, tau)] if not sol else np.c_[np.ones(len(To)), 20 - ema(To, tau), ema(G, tau)]
        c = np.linalg.lstsq(X[m], dT[m], rcond=None)[0]; r = dT[m] - X[m] @ c; rm = np.sqrt((r ** 2).mean())
        if best is None or rm < best[0]: best = (rm, tau, sol, c, X)
rm, tau, sol, c, X = best
fit = X @ c
hJ = 1.31 * np.round(fit[:744], 2) ** (1 / 3); hJ[:20] = 1.4996
print(f'선택: τ {tau} h, 일사 항 {"포함" if sol else "없음"}, 계수 {np.round(c, 5)}, 1월 Ti-Tsi RMSE {rm:.4f} ℃')
print(f'1월 재현: h RMSE {np.sqrt(((hJ - h) ** 2).mean()):.4f}, 최대 절대 {np.abs(hJ - h).max():.4f}')
dF = np.round(fit[744:], 2); hF = np.round(1.31 * dF ** (1 / 3), 4); hF[:20] = 1.4996
L = ['COM Climatic data Korea(inchan) February 2026, indoor h = 1.31(Ti-Tsi)^(1/3), Ti-Tsi from January-fitted response',
     'TIM 0 3600 672', 'FMT 7 1 1 0 3', 'DAT 32 37.477 126.624 9'] + [f'FHT\t{x:.4f}' for x in hF]
open(out, 'w', newline='').write('\r\n'.join(L) + '\r\n')
print(f'2월 Ti-Tsi {dF[20:].min():.2f} ~ {dF[20:].max():.2f} ℃, h {hF.min():.4f} ~ {hF.max():.4f}, 평균 {hF.mean():.4f} (1월 평균 {h.mean():.4f})')
