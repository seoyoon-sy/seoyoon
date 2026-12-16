import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Sans','axes.unicode_minus':False,'xtick.direction':'in','ytick.direction':'in','font.size':13})
O='/home/user/seoyoon/시정수_보정_정리/결과_측정기간/'; import os; os.makedirs(O,exist_ok=True)
R=pd.concat([pd.read_pickle(f'roll_{m}.pkl') for m in ['RF','KNN3','2차다항','ANN','SVR']])
R['오차%']=(R.예측-R.정답).abs()/R.정답*100; R['절대오차']=(R.예측-R.정답).abs(); R['차이']=R.예측-R.정답
C={1:'#5b7fa8',3:'#6aaa64',7:'#b07aa1'}; rng=np.random.default_rng(0)
for txt in [True,False]:
    fig,axs=plt.subplots(2,2,figsize=(13,9),sharey=True)
    for i,t in enumerate(['τ 없음','τ 22 h']):
        for j,(v,vl) in enumerate([('학습 (LOCO)','Training set'),('독립 (VOLTRA 10)','Test set')]):
            ax=axs[i,j]
            for g,(m,ml) in enumerate([('RF','Random forest'),('KNN3','KNN')]):
                for q,n in enumerate([1,3,7]):
                    d=R[(R.모델==m)&(R.τ==t)&(R.검증==v)&(R.일수==n)]['오차%'].values; x=g*1.0+(q-1)*0.26
                    ax.boxplot(d,positions=[x],widths=0.2,showfliers=False,patch_artist=True,boxprops=dict(facecolor=C[n],alpha=.85),medianprops=dict(color='k'),whiskerprops=dict(color='k'),capprops=dict(color='k'))
                    ax.scatter(x+rng.uniform(-0.08,0.08,len(d)),d,s=2,color=C[n],alpha=.6,zorder=1)
                    ax.scatter([x],[d.mean()],marker='D',s=55,color='#e03a2f',edgecolor='k',zorder=4)
            ax.set_xticks([0,1]); ax.set_xticklabels(['Random forest','KNN'] if txt else ['','']); ax.set_ylim(0,20); ax.grid(axis='y',alpha=.3)
            if txt: ax.text(0.03,0.93,f"({'abcd'[i*2+j]}) {vl}, {'no τ' if t=='τ 없음' else 'τ = 22 h'}",transform=ax.transAxes,fontsize=14)
            if j==0 and txt: ax.set_ylabel('Prediction error (%)')
    if txt:
        from matplotlib.patches import Patch; from matplotlib.lines import Line2D
        h=[Patch(color=C[n],label=f'{n} day') for n in [1,3,7]]+[Line2D([],[],marker='D',ls='',color='#e03a2f',mec='k',label='MAPE')]
        fig.legend(handles=h,loc='upper right',ncol=4,frameon=True,bbox_to_anchor=(0.98,1.0))
    fig.tight_layout(rect=(0,0,1,0.95)); fig.savefig(O+f'측정기간_1_3_7일_시정수전후{"" if txt else "_notext"}.png',dpi=250); plt.close(fig)
T=R.groupby(['검증','τ','모델','일수']).agg(MAPE=('오차%','mean'),평균절대오차=('절대오차','mean'),평균차이=('차이','mean'),샘플수=('오차%','size')).reset_index()
with pd.ExcelWriter(O+'측정기간_결과.xlsx') as w:
    for k in ['MAPE','평균절대오차','평균차이']: T.pivot_table(index=['검증','τ','모델'],columns='일수',values=k,sort=False).round(4 if k!='MAPE' else 2).to_excel(w,sheet_name=k)
for k in ['MAPE','평균절대오차']:
    print('==',k); print(T.pivot_table(index=['검증','모델','τ'],columns='일수',values=k).round(4 if k!='MAPE' else 2).to_string())
