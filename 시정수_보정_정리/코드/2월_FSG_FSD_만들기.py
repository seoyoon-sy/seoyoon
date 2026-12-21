"""TRNSYS Type16 출력(inc_output.txt)으로 VOLTRA 일사 함수 파일(FSG, FSD)을 만든다.
1월 Wall_IG2.FSG, Wall_ID2.FSD와 같은 형식: 출력을 3.6으로 나누고 앞 672행을 행 이동 없이 쓴다.
사용: python 2월_FSG_FSD_만들기.py inc_output.txt 출력폴더
확인: 시간이 744부터 시작해야 한다(START=744, 2월 태양 위치). 0부터면 멈춘다.
"""
import sys, os, numpy as np, pandas as pd
src, out = sys.argv[1], sys.argv[2]
a = pd.read_csv(src, sep=r'\s+', skiprows=1, header=None).iloc[:, :4].astype(float).values
assert a[0, 0] == 744, f'첫 시간이 {a[0,0]}: START=744로 돌린 출력이 아님 (1월 태양 위치)'
N = 672
G = a[:N, 2] / 3.6
D = a[:N, 3] / 3.6
assert G.max() > 300, '전일사 최대가 너무 작음: 배율 3.6이 아닌 것 같음'
r = D.sum() / G.sum()
assert r < 0.7, f'확산/전일사 합 비율 {r:.3f}: 배율 1로 돌린 출력으로 보임'
os.makedirs(out, exist_ok=True)
def write(fn, tag, name, v):
    L = [f'COM Incheon horizontal {name} solar radiation converted from TRNSYS Type16 output (February)',
         f'TIM 0 3600 {N}', 'FMT 7 1 1 0 800', 'DAT 32 37.477 126.624 9']
    L += [f'{tag}\t{x:.1f}' for x in v]
    open(os.path.join(out, fn), 'w', newline='').write('\r\n'.join(L) + '\r\n')
write('Wall_IG2_Feb.FSG', 'FSG', 'global', G)
write('Wall_ID2_Feb.FSD', 'FSD', 'diffuse', D)
print(f'행 {N}, 전일사 합 {G.sum():.0f}, 확산 합 {D.sum():.0f}, 비율 {r:.3f}, 최대 {G.max():.1f} W/m2')
