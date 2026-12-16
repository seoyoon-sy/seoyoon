import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.family']='NanumGothic'; plt.rcParams['axes.unicode_minus']=False
O='/home/user/seoyoon/시정수_보정_정리/결과_KNN민감도/'; import os; os.makedirs(O,exist_ok=True)
R=pd.read_pickle('knnk_all.pkl'); K=sorted(R.k.unique())
G=[('교차검증 (LOCO)','#000000','-'),('독립 VOLTRA 10벽','#1f5fbf','-'),('실내 18 ℃ (독립 9벽)','#d62728','-'),('실내 22 ℃ (독립 9벽)','#ff7f0e','-'),
   ('열용량 x0.8 (독립 9벽)','#2ca02c','--'),('열용량 x1.2 (독립 9벽)','#17becf','--'),('비난방: 난방 전','#9467bd',':'),('비난방: 난방 직후','#8c564b',':'),('비난방: 안정','#e377c2',':')]
fig,axs=plt.subplots(1,2,figsize=(15,6.3),sharey=True)
for ax,t in zip(axs,['τ 없음','τ 22 h']):
    for g,c,ls in G:
        d=R[(R.τ==t)&(R.검증==g)].set_index('k').R2.reindex(K); ax.plot(K,d.values,ls,marker='o',ms=4,color=c,lw=1.8,label=g)
    ax.axvline(3,color='0.5',lw=1); ax.text(3.1,0.505,'현재 k = 3',color='0.4',fontsize=10)
    ax.set_xscale('log'); ax.set_xticks(K); ax.set_xticklabels(K); ax.minorticks_off(); ax.set_ylim(0.5,1.0); ax.grid(alpha=.3)
    ax.set_title('보정 없음' if t=='τ 없음' else 'τ 22 h 보정',fontsize=14); ax.set_xlabel('이웃 수 k',fontsize=12)
axs[0].set_ylabel('R²',fontsize=13)
axs[1].legend(loc='lower right',fontsize=9.5,ncol=2)
fig.suptitle('KNN 이웃 수 민감도. 학습: VOLTRA 20 ℃ 30벽 / 실내온도, 열용량 시험은 모사기',fontsize=12)
fig.tight_layout(rect=(0,0,1,0.95)); fig.savefig(O+'KNN_k_민감도.png',dpi=200); plt.close(fig)
with pd.ExcelWriter(O+'KNN_k_민감도.xlsx') as w:
    for k in ['R2','평균차이','MAPE']: R.pivot_table(index=['τ','검증'],columns='k',values=k).round(4 if k=='평균차이' else 3).to_excel(w,sheet_name=k)
