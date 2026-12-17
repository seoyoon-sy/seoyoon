import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.family']='NanumGothic'; plt.rcParams['axes.unicode_minus']=False
O='/home/user/seoyoon/시정수_보정_정리/결과_KNN민감도/'
R=pd.read_pickle('knnkw_all.pkl'); K=sorted(R.k.unique())
MS=[('보정 없음','#9a9a9a'),('22 h 고정','#1f5fbf'),('벽별 τ','#d9731a')]
fig,axs=plt.subplots(2,3,figsize=(16,8.6),sharey=True)
for i,g in enumerate(['독립 9벽','학습벽 LOCO']):
    for j,l in enumerate([18,20,22]):
        ax=axs[i,j]
        for t,c in MS:
            d=R[(R.검증==g)&(R.실내==l)&(R.τ==t)].set_index('k').R2.reindex(K); ax.plot(K,d.values,'-o',ms=4,color=c,lw=1.8,label=t)
        ax.axvline(3,color='0.6',lw=1); ax.set_xscale('log'); ax.set_xticks(K); ax.set_xticklabels(K,fontsize=9); ax.minorticks_off()
        ax.set_ylim(0.55,1.0); ax.grid(alpha=.3)
        if i==0: ax.set_title(f'실내 {l} ℃',fontsize=14)
        if j==0: ax.set_ylabel(f'{g}\nR²',fontsize=12)
        if i==1: ax.set_xlabel('이웃 수 k (세로선: 현재 k = 3)',fontsize=11)
axs[0,0].legend(loc='lower right',fontsize=11)
fig.suptitle('KNN 이웃 수 민감도, 실내온도별. 학습: VOLTRA 20 ℃ 30벽 / 시험: 모사기 실내 고정. 벽별 τ는 각 벽의 30일 데이터로 고름',fontsize=12)
fig.tight_layout(rect=(0,0,1,0.95)); fig.savefig(O+'KNN_k_민감도_실내18_20_22_벽별τ.png',dpi=200); plt.close(fig)
with pd.ExcelWriter(O+'KNN_k_민감도_실내18_20_22_벽별τ.xlsx') as w:
    for k in ['R2','평균차이','MAPE']: R.pivot_table(index=['검증','실내','τ'],columns='k',values=k).round(4 if k=='평균차이' else 3).to_excel(w,sheet_name=k)
