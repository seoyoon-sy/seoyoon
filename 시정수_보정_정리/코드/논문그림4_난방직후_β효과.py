"""그림 4. 난방 직후 밤에서 조건부 실내 변동 보정(β)의 효과. 인자 ko/en.
(a), (b) 독립 9벽(3D 모사기, Model A 제외), 5개 모델의 예측 Ψ와 정답 Ψ  (c) 모델별 R²  (d) β를 바꿨을 때 5개 모델 평균 R²
학습: VOLTRA 1월 실내 20 ℃ 30벽. 자료: 결과_논문그림/자료/그림4_난방직후_예측.csv"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from 논문그림_공통 import *
import numpy as np, pandas as pd
L = sys.argv[1] if len(sys.argv) > 1 else 'en'; setup(L)
T = {'en': dict(a='Outdoor history correction only', b=r'With indoor correction ($\beta$ = 0.839)', c='By regression model', d=r'Sensitivity to $\beta$',
                x=r'Reference $\Psi$ (W/(m·K))', y=r'Predicted $\Psi$ (W/(m·K))', r2=r'$R^2$ (–)', r2m=r'$R^2$ (mean of 5 models)', bx=r'$\beta$ (–)',
                m=['Polynomial', 'ANN', 'KNN', 'RF', 'SVR'], n0='No correction', n1='Outdoor history', n2=r'Outdoor history + $\beta$', t1='30 training walls (left-out)', t2='9 independent walls', iq=r'Interquartile range of $\beta$', st='Mean of 5 models\n' + r'$R^2$ = {:.3f}' + '\nRMSE = {:.3f} W/(m·K)'),
     'ko': dict(a='외기 이력 보정만', b=r'실내 변동 보정 추가 ($\beta$ = 0.839)', c='회귀 모델별', d=r'$\beta$ 값에 대한 민감도',
                x=r'정답 $\Psi$ (W/(m·K))', y=r'예측 $\Psi$ (W/(m·K))', r2=r'$R^2$ (-)', r2m=r'$R^2$ (5개 모델 평균)', bx=r'$\beta$ (-)',
                m=['2차 다항', 'ANN', 'KNN', 'RF', 'SVR'], n0='보정 없음', n1='외기 이력만', n2=r'외기 이력 + $\beta$', t1='학습 벽체 30개 (하나 빼기)', t2='독립 벽체 9개', iq=r'$\beta$ 사분위 범위', st='5개 모델 평균\n' + r'$R^2$ = {:.3f}' + '\nRMSE = {:.3f} W/(m·K)')}[L]
MOD = ['2차다항', 'ANN', 'KNN3', 'RF', 'SVR']; MK = ['o', 's', '^', 'D', 'v']
D = pd.read_csv(DAT / '그림4_난방직후_예측.csv'); r2 = lambda y, p: 1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
Q = D.groupby(['시험', '방법', '모델'], sort=False).apply(lambda g: pd.Series(dict(R2=r2(g['정답'], g['예측']), RMSE=np.sqrt(((g['예측'] - g['정답']) ** 2).mean()))), include_groups=False).reset_index()
A = Q.groupby(['시험', '방법'], sort=False)[['R2', 'RMSE']].mean()
T1, T2 = 'T1 학습 30벽 (VOLTRA)', 'T2 독립 9벽 (3D 모사기)'; M0, M1, M2 = '보정 없음', 'β 0 (외기 이력만)', 'β 0.839 (본 방법)'
fig, axs = plt.subplots(2, 2, figsize=(190 * MM, 146 * MM), layout='constrained'); a, b, c, d = axs.ravel()
for z, m, col in ((a, M1, ORANGE), (b, M2, BLUE)):
    z.plot([0.3, 1], [0.3, 1], color=INK, lw=0.7, zorder=1)
    for md, mk, nm in zip(MOD, MK, T['m']):
        g = D[(D['시험'] == T2) & (D['방법'] == m) & (D['모델'] == md)]; z.plot(g['정답'], g['예측'], mk, ms=4.6, mfc=col, mec='white', mew=0.5, alpha=0.9, label=nm, zorder=3)
    z.set(xlim=(0.32, 0.92), ylim=(0.32, 0.92), xlabel=T['x'], ylabel=T['y']); z.set_box_aspect(0.72); z.legend(loc='lower right')
    v = A.loc[(T2, m)]; z.text(0.03, 0.96, T['st'].format(v.R2, v.RMSE), transform=z.transAxes, va='top', fontsize=8, linespacing=1.5)
x = np.arange(5); grid(c)
for k, (m, col, lab) in enumerate(((M0, '#bdbdbd', T['n0']), (M1, ORANGE, T['n1']), (M2, BLUE, T['n2']))):
    y = Q[(Q['시험'] == T2) & (Q['방법'] == m)].set_index('모델')['R2'][MOD].values
    c.bar(x + (k - 1) * 0.27, y, 0.24, color=col, lw=0, label=lab, zorder=3)
    for i, v in zip(x, y): c.text(i + (k - 1) * 0.27, v + 0.012, f'{v:.2f}', ha='center', fontsize=6)
c.set_xticks(x, T['m']); c.tick_params(axis='x', length=0); c.set(ylim=(0, 1.22), ylabel=T['r2']); c.set_yticks(np.arange(0, 1.01, 0.2)); c.legend(loc='upper center', ncol=3, columnspacing=1.2, handlelength=1.3, handletextpad=0.5, borderpad=0.2)
grid(d); d.axvspan(0.695, 1.156, color=BLUE, alpha=0.13, lw=0, label=T['iq'])
bv = [0, 0.695, 0.839, 1.156]; bn = [M1, 'β 0.695', M2, 'β 1.156']
for t, col, mk, ls, mf, lab in ((T1, BLUE, 'o', '-', BLUE, T['t1']), (T2, ORANGE, 's', (0, (4, 2)), 'white', T['t2'])):
    y = [A.loc[(t, n), 'R2'] for n in bn]; d.plot(bv, y, color=col, marker=mk, ls=ls, ms=4.5, mfc=mf, mec=col, mew=1, label=lab, zorder=3)
    for u, v in zip(bv, y): d.annotate(f'{v:.3f}', (u, v), xytext=(0, 6) if t == T1 else (6 if u == 0.695 else 0, -11), textcoords='offset points', ha='center', fontsize=6.5)
d.set(xlim=(-0.1, 1.3), ylim=(0.55, 1.0), xlabel=T['bx'], ylabel=T['r2m']); d.set_xticks([0, 0.695, 0.839, 1.156], ['0', '0.695', '0.839', '1.156']); d.legend(loc='lower right')
for z, s, t in zip((a, b, c, d), 'abcd', (T['a'], T['b'], T['c'], T['d'])): tag(z, s, t)
save(fig, '그림4_난방직후_β효과', L)
