"""그림 5. 보정에 넣는 기상청 외기가 현장 외기와 다를 때의 예측 성능. 독립 10벽(VOLTRA 1월 실내 20 ℃), 5개 모델 평균. 인자 ko/en.
학습: VOLTRA 1월 실내 20 ℃ 30벽, 어긋남 없는 외기. 자료: 결과_논문그림/자료/그림5_외기어긋남_5모델평균.csv"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from 논문그림_공통 import *
import numpy as np, pandas as pd
L = sys.argv[1] if len(sys.argv) > 1 else 'en'; setup(L)
T = {'en': dict(a='Constant offset', b='Time shift', c='Hourly fluctuation', x1='Station minus site temperature (°C)', x2='Delay of station data (h)', x3='Standard deviation (°C)', y=r'$R^2$ (mean of 5 models)',
                n='No correction (site sensor)', w1='Mode 1: station history as is', w2='Mode 2: station history shifted to site level', w3='Mode 3: station data only, no site sensor'),
     'ko': dict(a='일정한 온도 차이', b='시간 어긋남', c='시간별 흔들림', x1='기상청 − 현장 외기 (℃)'.replace('−', '-'), x2='기상청 자료가 늦은 시간 (h)', x3='표준편차 (℃)', y=r'$R^2$ (5개 모델 평균)',
                n='보정 없음 (현장 외기 센서)', w1='방식 1: 기상청 이력을 그대로', w2='방식 2: 현장 온도에 맞춰 옮긴 이력', w3='방식 3: 기상청만, 현장 센서 없음')}[L]
D = pd.read_csv(DAT / '그림5_외기어긋남_5모델평균.csv', dtype={'크기': str}); D = D[D['시험'] == '독립 10벽']
base = D[D['방식'] == '방식 1, 2 기준']['R2'].iloc[0]
def ser(w, kind, levs): return [D[(D['방식'] == w) & ((D['종류'] == '없음') if l == 0 else ((D['종류'] == kind) & (D['크기'] == (f'{l:+d}' if kind != '시간별 흔들림 (℃)' else str(l)))))]['R2'].iloc[0] for l in levs]
fig, ax = plt.subplots(1, 3, figsize=(190 * MM, 76 * MM), sharey=True, gridspec_kw=dict(width_ratios=[1.25, 1.25, 0.8]), layout='constrained')
for z, kind, levs in ((ax[0], '일정한 차이 (℃)', range(-3, 4)), (ax[1], '시간 어긋남 (h)', range(-3, 4)), (ax[2], '시간별 흔들림 (℃)', range(0, 3))):
    grid(z); z.axhline(base, color=INK, lw=0.9, ls=(0, (4, 2)), label=T['n'])
    for w, col, mk, mf in (('방식 3', GRAY, '^', 'white'), ('방식 1', ORANGE, 's', 'white'), ('방식 2', BLUE, 'o', BLUE)):
        z.plot(list(levs), ser(w, kind, levs), color=col, marker=mk, ms=4.4, mfc=mf, mec=col, mew=1, label=T['w' + w[-1]], zorder=3)
    z.set_xticks(list(levs))
ax[0].set(ylim=(0.35, 1.0), xlabel=T['x1'], ylabel=T['y']); ax[1].set_xlabel(T['x2']); ax[2].set(xlabel=T['x3'], xlim=(-0.2, 2.2))
h, l = ax[0].get_legend_handles_labels(); o = [0, 2, 3, 1]; fig.legend([h[i] for i in o], [l[i] for i in o], loc='outside lower center', ncol=2 if L == 'en' else 4, fontsize=7.5)
for z, s, t in zip(ax, 'abc', (T['a'], T['b'], T['c'])): tag(z, s, t)
save(fig, '그림5_외기자료_어긋남', L); print('보정 없음', base)
