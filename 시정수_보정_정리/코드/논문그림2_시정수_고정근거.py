"""그림 2. 외기 이력 시정수를 22 h 하나로 고정한 근거. 인자 ko/en.
(a) 학습 30벽(VOLTRA 1월, 실내 20 ℃) 벽별 τ와 Ψ  (b) 재료 밀도 배율별 벽별 τ(2D 모사기, 학습 30벽)
(c) 밤 수별로, 그 밤들만으로 고른 τ가 30밤 τ와 25 % 이내인 비율(VOLTRA)  (d) 밀도 배율별 학습벽 교차검증 R², 5개 모델 평균(2D 모사기로 시험)"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from 논문그림_공통 import *
import numpy as np, pandas as pd
L = sys.argv[1] if len(sys.argv) > 1 else 'en'; setup(L)
T = {'en': dict(a='Wall-specific time constant (30 training walls)', b='Effect of thermal mass on the time constant',
                c='Nights needed to identify a wall-specific value', d='Prediction performance',
                psi=r'Linear thermal transmittance, $\Psi$ (W/(m·K))', tau=r'Time constant, $\tau$ (h)', med='Median, 22 h', iqr='Interquartile range, 20–26 h',
                rho='Density relative to design (–)', mb='Median and interquartile range', prop=r'Proportional to density',
                nn='Number of consecutive measurement nights', sh='Share within ±25% of 30-night value (%)', tr='30 training walls', te='10 independent walls',
                r2=r'$R^2$ (mean of 5 models)', n0='No correction', n1=r'Fixed $\tau$ = 22 h', n2=r'Wall-specific $\tau$ (30 nights)', band='±20%'),
     'ko': dict(a='벽체별 시정수 (학습 벽체 30개)', b='열용량에 따른 시정수', c='벽체별 시정수를 찾는 데 필요한 밤 수', d='예측 성능',
                psi=r'선형열관류율 $\Psi$ (W/(m·K))', tau=r'시정수 $\tau$ (h)', med='중앙값 22 h', iqr='사분위 범위 20~26 h',
                rho='설계값 대비 밀도 배율 (-)', mb='중앙값과 사분위 범위', prop='밀도에 비례',
                nn='연속 측정 밤 수', sh='30밤 값과 ±25% 이내인 비율 (%)', tr='학습 벽체 30개', te='독립 벽체 10개',
                r2=r'$R^2$ (5개 모델 평균)', n0='보정 없음', n1=r'$\tau$ = 22 h 고정', n2=r'벽체별 $\tau$ (30밤으로 산정)', band='±20%')}[L]
W = pd.read_csv(DAT / '학습30벽_τ_β.csv')
X = pd.read_excel(R / '결과_VOLTRA20학습/열용량시험_모사기.xlsx', sheet_name='벽별τ_전체'); X = X[X['구분'] == '학습']
N = pd.read_excel(R / '결과_벽별τ/벽별τ_결과_모음.xlsx', sheet_name='밤수시험'); N['구분'] = N['구분'].ffill()
Q = pd.read_excel(R / '결과_두트랙비교/열용량_두트랙_결과.xlsx', sheet_name='R2_학습벽 L'); Q['τ'] = Q['τ'].ffill()
Q = Q[Q['모델'].isin(['2차다항', 'ANN', 'KNN3', 'RF', 'SVR'])]
FB = [0.5, 1, 2, 4]; FC = [0.5, 0.8, 0.9, 1, 1.1, 1.2, 2, 4]
r2 = lambda t: Q[Q['τ'] == t][FC].astype(float).mean().values
fig, axs = plt.subplots(2, 2, figsize=(190 * MM, 128 * MM), layout='constrained'); a, b, c, d = axs.ravel()
q1, md, q3 = np.percentile(W.tau, [25, 50, 75]); assert (q1, md, q3) == (20, 22, 26)
a.axhspan(q1, q3, color=BLUE, alpha=0.13, lw=0, label=T['iqr']); a.axhline(md, color=BLUE, lw=1.4, label=T['med'])
a.plot(W.psi, W.tau, 'o', ms=4.2, color=INK, mec='white', mew=0.5, zorder=3)
a.set(xlim=(0.32, 0.84), ylim=(0, 50), xlabel=T['psi'], ylabel=T['tau']); a.legend(loc='lower left')
P = np.array([np.percentile(X[X['밀도배'] == f]['τ(4~400)'], [25, 50, 75]) for f in FB])
b.plot([0.42, 4.8], [22 * 0.42, 22 * 4.8], color=MUTE, lw=0.8, ls=(0, (4, 2)), label=T['prop'])
b.errorbar(FB, P[:, 1], yerr=[P[:, 1] - P[:, 0], P[:, 2] - P[:, 1]], fmt='o', color=BLUE, ms=5, mec='white', mew=0.6, capsize=2.5, elinewidth=1, capthick=1, label=T['mb'], zorder=3)
for x, y in zip(FB, P[:, 1]): b.annotate(f'{y:.0f} h', (x, y), xytext=(7, -9) if x == 0.5 else (-7, 5), ha='left' if x == 0.5 else 'right', textcoords='offset points', fontsize=7)
b.set_xscale('log', base=2); b.set_yscale('log', base=2); b.minorticks_off()
b.set_xticks(FB, ['0.5', '1', '2', '4']); b.set_yticks([8, 16, 32, 64, 128], ['8', '16', '32', '64', '128']); b.set(xlim=(0.42, 5.2), ylim=(7, 180), xlabel=T['rho'], ylabel=T['tau']); b.legend(loc='upper left')
grid(c)
for g, col, mk, lab, mf in (('학습 30벽', BLUE, 'o', T['tr'], BLUE), ('독립 10벽', ORANGE, 's', T['te'], 'white')):
    z = N[N['구분'] == g]; c.plot(z['밤 수'], z['25 % 이내 비율'] * 100, color=col, marker=mk, ms=4, mfc=mf, mec=col, mew=1, ls='-' if g[0] == '학' else (0, (4, 2)), label=lab)
c.set(xlim=(0, 22), ylim=(0, 108), xlabel=T['nn'], ylabel=T['sh']); c.set_xticks([3, 5, 7, 10, 14, 21]); c.legend(loc='lower right')
x = np.array(FC); grid(d); d.axvspan(0.8, 1.2, ymin=0.25, color='#ececec', lw=0); d.text(0.98, 0.985, T['band'], ha='center', va='center', fontsize=7, color=MUTE)
for t, col, mk, lab, ls, mf in (('트랙2 벽별 τ (x4는 4~400)', ORANGE, 's', T['n2'], (0, (4, 2)), 'white'), ('트랙1 τ 22 h', BLUE, 'o', T['n1'], '-', BLUE), ('τ 없음', GRAY, '^', T['n0'], '-', GRAY)):
    d.plot(x, r2(t), color=col, marker=mk, ms=4, mfc=mf, mec=col, mew=1, ls=ls, label=lab, zorder=3)
d.set_xscale('log', base=2); d.minorticks_off(); d.set_xticks([0.5, 0.8, 1, 1.2, 2, 4], ['0.5', '0.8', '1', '1.2', '2', '4']); d.set(xlim=(0.46, 4.4), ylim=(0.6, 1.0), xlabel=T['rho'], ylabel=T['r2']); d.legend(loc='lower left')
for z, s, t in zip((a, b, c, d), 'abcd', (T['a'], T['b'], T['c'], T['d'])): tag(z, s, t)
save(fig, '그림2_시정수_고정근거', L)
