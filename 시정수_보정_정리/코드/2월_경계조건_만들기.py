"""2월 VOLTRA 경계조건 파일(외기온, 실내온도, 실외 대류계수, 실내 대류계수 초기값)을 1월 파일과 같은 방식으로 만든다.
1월에서 확인한 관계:
  실외 대류계수 = 8.0618097 x 풍속^0.605 (1월 744시간 모두 일치)
  실내 대류계수 = 1.31 x (Ti - Tsi)^(1/3), Ti - Tsi는 0.01 ℃ 단위로 반올림. 처음 20시간은 초기 가정 1.5 ℃ (h = 1.4996).
  실내 대류계수는 VOLTRA 표면온도로 수렴시키는 값이라 여기서는 초기값(1.4996 고정)만 만든다.
사용: python 2월_경계조건_만들기.py 기상엑셀.xlsx 출력폴더
"""
import sys, os, numpy as np, pandas as pd
xl, out = sys.argv[1], sys.argv[2]
x = pd.read_excel(xl, '인천_2월')
assert len(x) == 672 and str(x['일시'].iloc[0]).startswith('2026-02-01 00')
T = x['기온(°C)'].values.astype(float); v = x['풍속(m/s)'].values.astype(float)
assert v.min() > 0
N = 672
os.makedirs(out, exist_ok=True)
def write(fn, head, tag, vals, fmt):
    L = head + [f'{tag}\t{fmt(a)}' for a in vals]
    open(os.path.join(out, fn), 'w', newline='').write('\r\n'.join(L) + '\r\n')
com = 'COM Climatic data Korea(inchan) February 2026'
write('wall_TO_Feb.FTE', [com, f'TIM 0 3600 {N}', 'FMT 7 1 1 -20 20', 'DAT 32 37.477 126.624 9'], 'FTE', T, lambda a: f'{a:g}')
write('Wall_TI_Feb.FTE', [com, f'TIM 0 3600 {N}', 'FMT 7 1 1 10 30', 'DAT 32 37.477 126.624 9'], 'FTE', np.full(N, 20.0), lambda a: f'{a:g}')
ho = 8.0618097 * v ** 0.605
write('Wall_HO_Feb.FHT', [com, f'TIM 0 3600 {N}', 'FMT 7 1 1 0 35', 'DAT 32 37.477 126.624 9'], 'FHT', ho, lambda a: f'{a:.8f}')
hi0 = np.full(N, round(1.31 * 1.5 ** (1 / 3), 4))
write('Wall_HI_Feb_초기값.FHT', [com + ' initial guess Ti-Tsi 1.5 C', f'TIM 0 3600 {N}', 'FMT 7 1 1 0 3', 'DAT 32 37.477 126.624 9'], 'FHT', hi0, lambda a: f'{a:.4f}')
print(f'외기 {T.min()} ~ {T.max()} ℃, 실외 대류계수 {ho.min():.2f} ~ {ho.max():.2f}, 실내 초기값 {hi0[0]}')
