import pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Sans','axes.unicode_minus':False,'font.size':12})
O='/home/user/seoyoon/시정수_보정_정리/결과_측정구간/'
R=pd.read_pickle('winST2.pkl'); R['k']=R.시험+'/'+R.단계
W14,WB='18~07시 (14 h)','06~07시 (2 h)'
# 5개 모델 평균 교차검증 R² 1등 구간 확인 (학습 데이터로만 고른 것)
M=R[R.k=='LOCO/전체'].groupby('구간').R2.mean(); assert M.idxmax()==WB, M.idxmax()
K=[('LOCO/전체','Cross-\nvalidation\n(30 walls)'),('독립 10벽/전체','Independent\n10 walls'),('VOLTRA 비난방/비난방 전','Non-heating\nbefore\n(nights 1–2)'),
   ('VOLTRA 비난방/난방 직후','Heating\nonset\n(night 3)'),('VOLTRA 비난방/안정','Stabilized\n(nights 4–30)'),('모사 18 ℃ LOCO/전체','Indoor\n18 °C\n(emulator)'),('모사 22 ℃ LOCO/전체','Indoor\n22 °C\n(emulator)')]
MO=[('2차다항','Quadratic polynomial'),('ANN','ANN'),('KNN3','KNN (k = 3)'),('RF','Random forest'),('SVR','SVR')]
q=R[R.구간.isin([W14,WB])]
T=q.groupby(['모델','구간','k'])[['R2','RMSE','평균차이']].first().reset_index()
Tm=T.groupby(['구간','k'])[['R2','RMSE','평균차이']].mean().reset_index(); Tm['모델']='5개 모델 평균'
T=pd.concat([T,Tm]); MO.append(('5개 모델 평균','Mean of 5 models'))
C={W14:'#257de0',WB:'#f47230'}; LB={W14:'14 h (18:00–07:59), paper method',WB:'2 h (06:00–07:59), best 5-model mean cross-validation'}
for met,yl,lo,hi,fmt in [('R2','R²',-0.25,1.08,'{:.2f}'),('RMSE','RMSE (W/(m·K))',0,None,'{:.3f}')]:
    fig,axs=plt.subplots(3,2,figsize=(18,16),sharey=True); top=T[met].max()*1.15 if hi is None else hi
    for ax,(m,mt) in zip(axs.ravel(),MO):
        x=np.arange(len(K)); w=0.38
        for i,win in enumerate([W14,WB]):
            v=np.array([T[(T.모델==m)&(T.구간==win)&(T.k==k)][met].iloc[0] for k,_ in K])
            vb=np.clip(v,lo,None); xs=x+(i-0.5)*w
            ax.bar(xs,vb-lo if False else vb,w-0.04,color=C[win],label=LB[win],edgecolor='white',linewidth=2)
            for xx,vv,cv in zip(xs,v,vb):
                ax.text(xx,(cv if cv>=0 else 0)+top*0.01,fmt.format(vv)+(' ▼' if vv<lo else ''),ha='center',va='bottom',fontsize=9,rotation=90)
        ax.set_xticks(x); ax.set_xticklabels([l for _,l in K],fontsize=10); ax.set_ylim(lo,top); ax.set_title(mt,loc='left',fontsize=14)
        ax.axhline(0,color='#c2c2c2',lw=1); ax.grid(axis='y',color='#e7e7e7'); ax.set_axisbelow(True)
        for s in ['top','right']: ax.spines[s].set_visible(False)
        ax.set_ylabel(yl)
    h,l=axs[0,0].get_legend_handles_labels(); fig.legend(h,l,loc='upper center',ncol=2,fontsize=13,frameon=False,bbox_to_anchor=(0.5,0.952))
    note='Trained on VOLTRA 20 °C, 30 walls, January weather, no correction. ▼ = value below the axis, bar cut.' if met=='R2' else 'Trained on VOLTRA 20 °C, 30 walls, January weather, no correction.'
    fig.suptitle(f'{yl} by test condition: 14 h window vs best cross-validation window\n{note}',fontsize=15,y=0.995)
    fig.tight_layout(rect=(0,0,1,0.935)); fig.savefig(O+f'조건별_{met}_14h_vs_2h_06to07.png',dpi=200); plt.close(fig)
P=T.pivot_table(index=['모델','k'],columns='구간',values=['R2','RMSE','평균차이']).round(4)
P.to_excel(O+'조건별_14h_vs_2h_06to07_수치.xlsx')
print(P.to_string())
