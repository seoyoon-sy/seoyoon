"""논문 그림: 외기 이력 시간상수 22 h 고정의 근거 (3칸). 인자: ko 또는 en.
(a) 학습 30벽(VOLTRA 1월, 실내 20 ℃)의 벽별 τ와 Ψ, 중앙값 22 h
(b) 재료 밀도 배율에 따른 벽별 τ (2D 모사기, 학습 30벽, 중앙값과 사분위)
(c) 밀도 배율별 학습벽 교차검증 R² (5개 모델 평균): 보정 없음 / 22 h 고정 / 벽별 τ(상한)"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from pathlib import Path
L = sys.argv[1] if len(sys.argv) > 1 else 'en'
R = Path(__file__).resolve().parent.parent
TAU = pd.read_pickle('/tmp/claude-0/s/676462878000/scratchpad/g/indnh/tau_train.pkl')
for f in fm.findSystemFonts():
    if f.endswith('NanumGothic.ttf'):
        fm.fontManager.addfont(f); NG = fm.FontProperties(fname=f).get_name(); break
plt.rcParams.update({'font.family': NG if L == 'ko' else 'DejaVu Sans', 'axes.unicode_minus': False, 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8})
INK, MUTE, GRID = '#222222', '#6b6b6b', '#e3e3e3'
C1, C2, C3 = '#257de0', '#f47230', '#00b894'
T = {'ko': dict(a='(a) 학습 벽체 30개의 벽체별 시간상수', ax='선형열관류율 Ψ (W/(m·K))', ay='벽체별 시간상수 τ (h)',
                med='중앙값 22 h', iqr='사분위 범위 20~26 h',
                b='(b) 재료 밀도에 따른 시간상수', bx='재료 밀도 배율 (설계값 = 1)', by='벽체별 시간상수 τ (h)',
                bm='중앙값 (막대: 사분위 범위)', bp='밀도에 비례 (22 h × 배율)',
                c='(c) 시간상수 고정에 따른 예측 성능', cx='재료 밀도 배율 (설계값 = 1)', cy='R² (5개 모델 평균)',
                c0='보정 없음', c1='22 h 고정 (제안)', c2='벽체별 τ (상한, 현장 적용 불가)', band='±20 %'),
         'en': dict(a='(a) Wall-specific time constants (30 training walls)', ax='Linear thermal transmittance Ψ (W/(m·K))',
                ay='Wall-specific time constant τ (h)', med='Median 22 h', iqr='IQR 20–26 h',
                b='(b) Time constant vs. material density', bx='Material density factor (design = 1)', by='Wall-specific time constant τ (h)',
                bm='Median (bars: IQR)', bp='Proportional (22 h × factor)',
                c='(c) Prediction performance with a fixed time constant', cx='Material density factor (design = 1)', cy='R² (mean of 5 models)',
                c0='No correction', c1='Fixed 22 h (proposed)', c2='Wall-specific τ (upper bound, not field-applicable)', band='±20 %')}[L]
# (b), (c) 자료
X = pd.read_excel(R / '결과_VOLTRA20학습/열용량시험_모사기.xlsx', sheet_name='벽별τ_전체')
X = X[X['구분'] == '학습']
FB = [0.5, 1, 2, 4]
bq = np.array([np.percentile(X[X['밀도배'] == f]['τ(4~400)'], [25, 50, 75]) for f in FB])
Q = pd.read_excel(R / '결과_두트랙비교/열용량_두트랙_결과.xlsx', sheet_name='R2_학습벽 L')
Q['τ'] = Q['τ'].ffill(); Q = Q[Q['모델'].isin(['2차다항', 'ANN', 'KNN3', 'RF', 'SVR'])]
FC = [0.5, 0.8, 0.9, 1, 1.1, 1.2, 2, 4]
def r2(t): return Q[Q['τ'] == t][FC].astype(float).mean().values
r0, r1, r2w = r2('τ 없음'), r2('트랙1 τ 22 h'), r2('트랙2 벽별 τ (x4는 4~400)')
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
# (a)
a = ax[0]; v = TAU['tau'].values; q1, md, q3 = np.percentile(v, [25, 50, 75])
a.axhspan(q1, q3, color=C1, alpha=0.12, lw=0, label=T['iqr'])
a.axhline(md, color=C1, lw=2, label=T['med'])
a.scatter(TAU['psi'], TAU['tau'], s=46, color=INK, edgecolor='white', linewidth=1.2, zorder=3)
a.set_xlabel(T['ax']); a.set_ylabel(T['ay']); a.set_ylim(0, 50); a.set_title(T['a'], loc='left', fontsize=11)
a.legend(frameon=False, loc='upper left', fontsize=9)
# (b)
b = ax[1]; xs = np.array(FB)
b.plot([0.4, 4.4], [22 * 0.4, 22 * 4.4], color=MUTE, lw=1, ls='--', label=T['bp'])
b.errorbar(xs, bq[:, 1], yerr=[bq[:, 1] - bq[:, 0], bq[:, 2] - bq[:, 1]], fmt='o', color=C1, ms=8, mec='white', mew=1.5,
           capsize=4, lw=1.6, label=T['bm'], zorder=3)
for x, y in zip(xs, bq[:, 1]): b.annotate(f'{y:.0f} h', (x, y), xytext=(10, -4), textcoords='offset points', fontsize=9, color=INK)
b.set_xscale('log', base=2); b.set_yscale('log', base=2)
b.set_xticks(FB); b.set_xticklabels(['0.5', '1', '2', '4']); b.set_yticks([8, 16, 32, 64, 128]); b.set_yticklabels(['8', '16', '32', '64', '128'])
b.minorticks_off(); b.set_xlabel(T['bx']); b.set_ylabel(T['by']); b.set_title(T['b'], loc='left', fontsize=11)
b.legend(frameon=False, loc='upper left', fontsize=9)
# (c)
c = ax[2]; xc = np.array(FC)
c.axvspan(0.8, 1.2, color='#000', alpha=0.05, lw=0); c.text(1.0, 0.985, T['band'], ha='center', fontsize=9, color=MUTE)
for y, col, lab, mk in [(r2w, C2, T['c2'], 's'), (r1, C1, T['c1'], 'o'), (r0, C3, T['c0'], '^')]:
    c.plot(xc, y, color=col, lw=2, marker=mk, ms=7, mec='white', mew=1.2, label=lab, zorder=3)
c.set_xscale('log', base=2); c.set_xticks(FC); c.set_xticklabels(['0.5', '0.8', '', '1', '', '1.2', '2', '4']); c.minorticks_off()
c.set_ylim(0.6, 1.0); c.set_xlabel(T['cx']); c.set_ylabel(T['cy']); c.set_title(T['c'], loc='left', fontsize=11)
c.annotate(f'{r1[3]:.3f}', (1, r1[3]), xytext=(-8, 10), textcoords='offset points', fontsize=9, color=C1, ha='right')
c.legend(frameon=False, loc='lower left', fontsize=9)
for z in ax: z.grid(color=GRID, lw=0.6); z.set_axisbelow(True); z.tick_params(colors=INK)
fig.tight_layout()
out = R / '결과_논문그림' / f'시정수고정_근거_{L}.png'
fig.savefig(out, dpi=300, bbox_inches='tight'); print(out, 'R2 x1:', r1[3].round(4), r2w[3].round(4), r0[3].round(4))
