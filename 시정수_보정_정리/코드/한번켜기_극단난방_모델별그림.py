# 한번 켜기 극단 난방 학습 실험: 모델별 R2, RMSE 막대그림
import math, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from pathlib import Path
B = Path(__file__).resolve().parent.parent / '결과_실내쪽τ'
for f in fm.findSystemFonts():
    if 'NanumGothic' in f and 'Bold' not in f:
        fm.fontManager.addfont(f); plt.rcParams['font.family'] = fm.FontProperties(fname=f).get_name(); break
plt.rcParams['axes.unicode_minus'] = False
x = pd.read_excel(B / '한번켜기_극단난방학습_결과.xlsx', sheet_name='모델별')
T = [('VOLTRA 비난방', '난방 직후', 'VOLTRA 비난방: 난방 직후 (판정 핵심)'),
     ('VOLTRA 비난방', '비난방 전', 'VOLTRA 비난방: 난방 전'),
     ('VOLTRA 비난방', '안정', 'VOLTRA 비난방: 안정'),
     ('VOLTRA 20 ℃ LOCO', '전체', 'VOLTRA 20 ℃: 교차검증'),
     ('독립 10벽', '전체', '독립 10벽 (VOLTRA)'),
     ('3D 모사기 18 ℃', '전체', '3D 모사기: 실내 18 ℃'),
     ('3D 모사기 22 ℃', '전체', '3D 모사기: 실내 22 ℃'),
     ('새 난방 시작(2D 모사기, 참고)', '난방 직후', '참고 2D 모사기 새 난방 시작: 난방 직후')]
MOD = ['2차다항', 'ANN', 'KNN3', 'RF', 'SVR']
MET = [('M0', '지금 방법 (외기 이력 + β)', '#257de0'),
       ('M1', '극단 난방 학습', '#f47230'),
       ('M1-기본', '기준 모델 (3D 20 ℃만)', '#00b894')]
fig, axs = plt.subplots(4, 4, figsize=(20, 17))
w = 0.26
for k, (t, s, ttl) in enumerate(T):
    a1, a2 = axs[k // 2, 2 * (k % 2)], axs[k // 2, 2 * (k % 2) + 1]
    g = x[(x['시험'] == t) & (x['단계'] == s)]
    allr = []
    for j, (m, lab, c) in enumerate(MET):
        gg = g[g['방법'] == m].set_index('모델').loc[MOD]
        pos = [i + (j - 1) * w for i in range(len(MOD))]
        a1.bar(pos, gg['R2'], w - 0.03, color=c, label=lab)
        a2.bar(pos, gg['RMSE'], w - 0.03, color=c, label=lab)
        for p, v in zip(pos, gg['R2']):
            a1.text(p, v + 0.005 if v >= 0 else 0.005, f'{v:.3f}', ha='center', va='bottom', rotation=90, fontsize=7.5)
        allr += list(gg['R2'])
    lo = math.floor((min(allr) - 0.05) * 10) / 10
    a1.set_ylim(min(lo, 0.5), 1.12); a1.axhline(0, color='#888', lw=0.6)
    a2.set_ylim(0, max(0.12, g['RMSE'].max() * 1.15))
    for a, yl in ((a1, 'R²'), (a2, 'RMSE (W/(m·K))')):
        a.set_xticks(range(len(MOD))); a.set_xticklabels(MOD); a.set_ylabel(yl)
        a.grid(axis='y', color='#ddd', lw=0.6); a.set_axisbelow(True)
        for sp in ('top', 'right'): a.spines[sp].set_visible(False)
    a1.set_title(ttl + '\nR² (클수록 좋음)', fontsize=11, loc='left')
    a2.set_title('\nRMSE (작을수록 좋음)', fontsize=11, loc='left')
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=3, fontsize=12, frameon=False, bbox_to_anchor=(0.5, 0.995))
fig.suptitle('한 번 켜기 극단 난방 학습 실험: 모델별 결과 (모델 5개, RF random_state 0)', y=1.02, fontsize=14)
fig.tight_layout(rect=(0, 0, 1, 0.975))
fig.savefig(B / '한번켜기_극단난방_모델별.png', dpi=150, bbox_inches='tight')
print('ok')
