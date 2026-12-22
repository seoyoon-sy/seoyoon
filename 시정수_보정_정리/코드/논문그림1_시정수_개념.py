"""그림 1. 외기 이력 보정(시정수 22 h)의 개념. 인자 ko/en.
자료: VOLTRA 1월, 실내 20 ℃, 벽 '단열재 조정 0.01+결로 방지 단열재 7.4'(Ψ 0.748) -> 결과_논문그림/자료/그림1_시간별_Ψ0.748벽.csv"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from 논문그림_공통 import *
import numpy as np, pandas as pd
L = sys.argv[1] if len(sys.argv) > 1 else 'en'; setup(L)
T = {'en': dict(a='Outdoor temperature and its history', b='Weight of past outdoor temperature', c='Nightly temperature-difference ratio',
                day='Day of January', temp='Temperature (°C)', to=r'Outdoor, $T_o$', ta=r'History average, $T_{o,avg}$ ($\tau$ = 22 h)',
                hb='Hours before measurement (h)', w='Hourly weight (%)', cum='{} d: {:.0f}%', night='Night 18:00–07:00',
                r=r'$\Delta T_s/\Delta T$ (–)', r0=r'Uncorrected: $\Delta T_s/\Delta T$ (CV {:.1f}%)', r1=r'Corrected: $\Delta T_{{s,corr}}/\Delta T$ (CV {:.1f}%)'),
     'ko': dict(a='외기온도와 외기 이력', b='과거 외기가 차지하는 비중', c='밤 평균 온도차 비율',
                day='1월 날짜', temp='온도 (℃)', to=r'외기 $T_o$', ta=r'외기 이력 평균 $T_{o,avg}$ ($\tau$ = 22 h)',
                hb='측정 시점에서 거슬러 올라간 시간 (h)', w='시간별 비중 (%)', cum='{}일: {:.0f}%', night='밤 18:00~07:00',
                r=r'$\Delta T_s/\Delta T$ (-)', r0=r'보정 전 $\Delta T_s/\Delta T$ (변동계수 {:.1f}%)', r1=r'보정 후 $\Delta T_{{s,corr}}/\Delta T$ (변동계수 {:.1f}%)')}[L]
d = pd.read_csv(DAT / '그림1_시간별_Ψ0.748벽.csv')
N = np.array([np.arange(24 * n + 18, 24 * n + 32) for n in range(30)])
r0 = d.dTs.values[N].mean(1) / d.dT.values[N].mean(1); r1 = d.dTs_corr.values[N].mean(1) / d.dT.values[N].mean(1)
cv = lambda x: x.std() / x.mean() * 100
fig, ax = plt.subplots(1, 3, figsize=(190 * MM, 62 * MM), gridspec_kw=dict(width_ratios=[1.35, 0.95, 1.2]), layout='constrained')
a = ax[0]; h0, h1 = 24 * 5, 24 * 13; s = d.iloc[h0:h1 + 1]; x = s.hour / 24 + 1
for n in range(30):
    l, r = (24 * n + 18) / 24 + 1, (24 * n + 31) / 24 + 1
    if l >= h0 / 24 + 1 and r <= h1 / 24 + 1: a.axvspan(l, r, color='#ececec', lw=0, ymax=0.72, label=T['night'] if n == 5 else None)
a.plot(x, s.To, color=GRAY, lw=0.9, label=T['to']); a.plot(x, s.To_avg, color=BLUE, lw=1.6, label=T['ta'])
a.set_xlim(h0 / 24 + 1, h1 / 24 + 1); a.set_xlabel(T['day']); a.set_ylabel(T['temp']); a.set_ylim(-13, 19); a.set_yticks([-10, -5, 0, 5, 10]); a.set_xticks(range(6, 15)); a.legend(loc='upper left')
b = ax[1]; k = np.arange(0, 96); al = 1 - np.exp(-1 / 22); w = al * (1 - al) ** k * 100
b.bar(k + 0.5, w, width=1.0, color=[BLUE if i < 72 else '#c9c9c9' for i in k], lw=0)
for q in (1, 2, 3):
    b.axvline(24 * q, color=INK, lw=0.5, ls=(0, (3, 2))); b.text(24 * q + 1.5, 4.55 - 0.02, T['cum'].format(q, w[:24 * q].sum()), rotation=90, va='top', fontsize=7)
b.set_xlim(0, 96); b.set_xticks([0, 24, 48, 72, 96]); b.set_ylim(0, 4.7); b.set_xlabel(T['hb']); b.set_ylabel(T['w'])
c = ax[2]; n = np.arange(1, 31); grid(c)
c.plot(n, r0, color=GRAY, marker='o', ms=3.2, mfc='white', mew=0.9, lw=0.8, label=T['r0'].format(cv(r0)))
c.plot(n, r1, color=BLUE, marker='o', ms=3.2, mew=0, lw=1.2, label=T['r1'].format(cv(r1)))
c.set_ylim(0.10, 0.32); c.set_yticks([0.10, 0.15, 0.20, 0.25, 0.30]); c.set_xlim(0, 31); c.set_xticks([1, 5, 10, 15, 20, 25, 30]); c.set_xlabel(T['day']); c.set_ylabel(T['r']); c.legend(loc='upper right')
for z, s_, t in zip(ax, 'abc', (T['a'], T['b'], T['c'])): tag(z, s_, t)
save(fig, '그림1_시정수_개념', L); print('CV', cv(r0), cv(r1), '범위', r0.min(), r0.max(), r1.min(), r1.max(), '누적', [w[:24 * q].sum() for q in (1, 2, 3)])
