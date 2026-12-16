import sys; sys.path.insert(0,'.')
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
plt.rcParams['font.family']='NanumGothic'; plt.rcParams['axes.unicode_minus']=False
G='./'; O='/home/user/seoyoon/시정수_보정_정리/결과_두트랙비교/'
R=pd.concat([pd.read_pickle(G+f) for f in ['hc2_eval_2차다항_RF.pkl','hc2_eval_KNN3_ET.pkl','hc2_eval_ANN_SVR.pkl']])
TR=pd.read_pickle(G+'hc2_tau.pkl')
MS=['2차다항','RF','KNN3','ET','ANN','SVR']; FS=sorted(R.밀도배.unique())
TK=[('τ 없음','#9a9a9a','τ 보정 없음'),('트랙1 τ 22 h','#1f5fbf','트랙 1: τ 22 h 고정'),('트랙2 벽별 τ','#d9731a','트랙 2: 벽별 τ')]
fig,axs=plt.subplots(2,6,figsize=(22,8.2),sharey=True)
for i,g in enumerate(['학습벽 LOCO','독립 9벽']):
    for j,m in enumerate(MS):
        ax=axs[i,j]
        for t,col,lab in TK:
            d=R[(R.모델==m)&(R.τ==t)&(R.검증==g)].set_index('밀도배').R2.reindex(FS)
            ok=d>=d[1]-0.05
            ax.plot(FS,d.values,'-',color=col,lw=1.6,label=lab)
            ax.scatter(np.array(FS)[ok.values],d[ok].values,s=34,color=col,zorder=3)
            ax.scatter(np.array(FS)[~ok.values],d[~ok].values,s=34,facecolor='white',edgecolor=col,lw=1.4,zorder=3)
        ax.set_xscale('log'); ax.set_xticks(FS); ax.set_xticklabels([f'x{f:g}' if f in (0.5,0.8,1,1.2,2,4) else '' for f in FS],fontsize=10)
        ax.minorticks_off(); ax.axvspan(0.8,1.2,color='#e8f0e0',zorder=0); ax.grid(alpha=.3)
        ax.set_ylim(0.3,1.0)
        if i==0: ax.set_title(m,fontsize=14)
        if j==0: ax.set_ylabel(f'{g}\nR²',fontsize=13)
        if i==1: ax.set_xlabel('모든 재료 밀도 배율',fontsize=11)
h,l=axs[0,0].get_legend_handles_labels()
fig.legend(h,l,loc='upper center',ncol=3,fontsize=12,frameon=False,bbox_to_anchor=(0.5,0.995))
fig.text(0.5,0.925,'학습: VOLTRA 20 ℃ 30벽 / 검증: 모사기로 밀도를 바꾼 벽(실내 20 ℃ 고정). 연두 띠 = x0.8~x1.2. 속 찬 점 = 같은 트랙의 x1보다 R² 하락 0.05 이하, 빈 점 = 0.05 초과',ha='center',fontsize=11)
fig.tight_layout(rect=(0,0,1,0.91)); fig.savefig(O+'열용량_두트랙_R2.png',dpi=200); plt.close(fig)
with pd.ExcelWriter(O+'열용량_두트랙_결과.xlsx') as w:
    for g in ['학습벽 LOCO','독립 9벽']:
        R[R.검증==g].pivot_table(index=['τ','모델'],columns='밀도배',values='R2',sort=False).round(3).to_excel(w,sheet_name=f'R2_{g[:5]}')
        R[R.검증==g].pivot_table(index=['τ','모델'],columns='밀도배',values='평균치우침',sort=False).round(4).to_excel(w,sheet_name=f'치우침_{g[:5]}')
    TR.groupby(['밀도배','구분']).벽별τ.describe()[['min','25%','50%','75%','max']].to_excel(w,sheet_name='벽별τ')
for g in ['학습벽 LOCO','독립 9벽']:
    print('==',g); print(R[R.검증==g].pivot_table(index=['τ','모델'],columns='밀도배',values='R2',sort=False).round(3).to_string())
    print(R[R.검증==g].pivot_table(index=['τ','모델'],columns='밀도배',values='평균치우침',sort=False).round(4).to_string())
print(TR.groupby('밀도배').벽별τ.describe()[['min','25%','50%','75%','max']].to_string())
