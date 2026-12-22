"""그림 3. 조건부 실내 변동 보정(β)의 개념과 β 정하기. 인자 ko/en.
자료: 3D 모사기 계단 시험(외기 0 ℃, 일사 0, 실내 10 -> 20 ℃). (a)~(c) 벽 '단열재 조정 0.01+결로 방지 단열재 7.4'(Ψ 0.748),
시간 간격 10분(1시간 간격은 계단 직후 Crank-Nicolson 수치 진동이 보임, β 0.761 대 0.756). (d) 학습 30벽, 1시간 간격(본 방법의 β)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from 논문그림_공통 import *
import numpy as np, pandas as pd
L = sys.argv[1] if len(sys.argv) > 1 else 'en'; setup(L); B = 0.839
T = {'en': dict(a='Response to an indoor temperature step', b='Surface temperature difference', c=r'Fitting $\beta$ for one wall', d=r'$\beta$ of the 30 training walls',
                t='Time after step (h)', temp='Temperature (°C)', ti=r'Indoor air, $T_i$', tp='Plain-wall surface', tj='Junction surface', dts=r'$\Delta T_s$ (°C)',
                m=r'Actual, $\Delta T_s$', s='Steady-state value', k=r'Corrected, $\Delta T_{s,corr}$', ov='Overshoot',
                x=r'Indoor deviation, $(T_i-T_{i,avg})/\Delta T$ (–)', y=r'Relative overshoot, $q/q_{ss}-1$ (–)', h='Hourly values, 2–200 h', f=r'This wall, $\beta$ = {:.2f}', rp=r'Representative, $\beta$ = 0.839',
                psi=r'Linear thermal transmittance, $\Psi$ (W/(m·K))', by=r'$\beta$ (–)', co='Coldest point at the corner', of='Coldest point away from the corner', med='Median, 0.839', iqr='Interquartile range, 0.70–1.16', wall='wall in (a)–(c)'),
     'ko': dict(a='실내온도 계단 상승에 대한 반응', b='표면온도차', c=r'벽체 하나의 $\beta$ 맞춤', d=r'학습 벽체 30개의 $\beta$',
                t='실내온도를 올린 뒤 지난 시간 (h)', temp='온도 (℃)', ti=r'실내 공기 $T_i$', tp='일반부 표면', tj='접합부 표면', dts=r'$\Delta T_s$ (℃)',
                m=r'실제 $\Delta T_s$', s='정상상태 값', k=r'보정한 $\Delta T_{s,corr}$', ov='부푼 양',
                x=r'실내 변동 $(T_i-T_{i,avg})/\Delta T$ (-)', y=r'상대적으로 부푼 정도 $q/q_{ss}-1$ (-)', h='시간별 값 (2~200 h)', f=r'이 벽체 $\beta$ = {:.2f}', rp=r'대표값 $\beta$ = 0.839',
                psi=r'선형열관류율 $\Psi$ (W/(m·K))', by=r'$\beta$ (-)', co='가장 차가운 점이 모서리', of='가장 차가운 점이 모서리 밖', med='중앙값 0.839', iqr='사분위 범위 0.70~1.16', wall='(a)~(c) 벽체')}[L]
h = pd.read_csv(DAT / '그림3_계단응답_Ψ0.748벽.csv'); W = pd.read_csv(DAT / '학습30벽_τ_β.csv')
qss = ((h.Tp - h.Tj) / (h.Ti - h.To))[600:].mean()
s = pd.read_csv(DAT / '그림3_계단응답_Ψ0.748벽_10분간격.csv')
s = pd.concat([pd.DataFrame(dict(t_h=[-12.0], Ti=10.0, To=0.0, Tp=s.Tp[0], Tj=s.Tj[0])), s], ignore_index=True)
t = s.t_h; dT = s.Ti - s.To; dTs = s.Tp - s.Tj; q = dTs / dT
e = np.full(len(s), 10.0)
for k in range(1, len(s)): al = 1 - np.exp(-(t[k] - t[k - 1]) / 22); e[k] = (1 - al) * e[k - 1] + al * s.Ti[k]
x = (s.Ti - e) / dT; cor = dTs * dT / (dT + B * (s.Ti - e))
w = W[W.wall == '단열재 조정 0.01+결로 방지 단열재 7.4'].iloc[0]
fig, axs = plt.subplots(2, 2, figsize=(190 * MM, 128 * MM), layout='constrained'); a, b, c, d = axs.ravel()
V = (t >= -12) & (t <= 120)
for y, col, lab, ls in ((s.Ti, GRAY, T['ti'], (0, (4, 2))), (s.Tp, BLUE, T['tp'], '-'), (s.Tj, ORANGE, T['tj'], '-')): a.plot(t[V], y[V], color=col, ls=ls, lw=1.4, label=lab)
a.set(xlim=(-12, 120), ylim=(6, 22), xlabel=T['t'], ylabel=T['temp']); a.legend(loc='lower right')
b.fill_between(t[V], qss * dT[V], dTs[V], where=(dTs[V] > qss * dT[V]), color='#c9c9c9', alpha=0.55, lw=0, label=T['ov'])
b.plot(t[V], qss * dT[V], color=INK, lw=0.9, ls=(0, (4, 2)), label=T['s']); b.plot(t[V], dTs[V], color=GRAY, lw=1.4, label=T['m']); b.plot(t[V], cor[V], color=BLUE, lw=1.4, label=T['k'])
b.set(xlim=(-12, 120), ylim=(2, 6.6), xlabel=T['t'], ylabel=T['dts']); b.legend(loc='lower right')
for z in (a, b): z.set_xticks([0, 24, 48, 72, 96, 120])
f = (t >= 2) & (t <= 200) & np.isclose((t + 0.05) % 1, 0.05, atol=1e-3); xx = np.array([0, 0.5]); y = q / qss - 1; bw = (x[f] * y[f]).sum() / (x[f] ** 2).sum(); print('이 벽 β(10분)', bw, '표의 β(1시간)', w.beta, '점', f.sum(), '최대 ΔTs', dTs.max(), t[dTs.idxmax()], '최대 부풂', y.max(), '정상', qss * 20, '보정 범위 2~120 h', cor[(t >= 2) & (t <= 120)].min(), cor[(t >= 2) & (t <= 120)].max())
c.axhline(0, color=GRID, lw=0.6); c.plot(x[f], y[f], 'o', ms=2.6, color=GRAY, mew=0, label=T['h']); c.plot(xx, bw * xx, color=ORANGE, lw=1.2, label=T['f'].format(bw)); c.plot(xx, B * xx, color=BLUE, lw=1.4, ls=(0, (4, 2)), label=T['rp'])
c.set(xlim=(0, 0.48), ylim=(-0.03, 0.42), xlabel=T['x'], ylabel=T['y']); c.legend(loc='upper left')
q1, md, q3 = np.percentile(W.beta, [25, 50, 75]); print('β 25/50/75', q1, md, q3); co = W.rep == 0
d.axhspan(q1, q3, color=BLUE, alpha=0.13, lw=0, label=T['iqr']); d.axhline(md, color=BLUE, lw=1.4, label=T['med'])
d.plot(W.psi[co], W.beta[co], 'o', ms=4.2, color=INK, mec='white', mew=0.5, label=T['co'], zorder=3); d.plot(W.psi[~co], W.beta[~co], 's', ms=3.8, mfc='white', mec=INK, mew=0.9, label=T['of'], zorder=3)
d.annotate(T['wall'], (w.psi, w.beta), xytext=(-6, -26), textcoords='offset points', ha='center', fontsize=7, arrowprops=dict(arrowstyle='-', lw=0.6, color=INK, shrinkB=3))
d.set_yscale('log', base=2); d.minorticks_off(); d.set_yticks([0.25, 0.5, 1, 2, 4, 8], ['0.25', '0.5', '1', '2', '4', '8']); d.set(xlim=(0.32, 0.84), ylim=(0.25, 11), xlabel=T['psi'], ylabel=T['by']); d.legend(loc='upper right')
for z, k, tt in zip((a, b, c, d), 'abcd', (T['a'], T['b'], T['c'], T['d'])): tag(z, k, tt)
save(fig, '그림3_β_개념', L)
