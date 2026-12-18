import pandas as pd, numpy as np, glob
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Sans','axes.unicode_minus':False,'font.size':13})
O='/home/user/seoyoon/시정수_보정_정리/결과_측정구간/'
MO=['2차다항','ANN','KNN3','RF','SVR']
d=pd.concat([pd.read_pickle(f) for f in glob.glob('winS_*.pkl')])
rows=[]
for (m,w,L,st,se),x in d.groupby(['모델','구간','길이','시작','시험']):
    phs=[('비난방 전',[1,2]),('난방 직후',[3]),('안정',list(range(4,31)))] if se=='VOLTRA 비난방' else [('전체',list(range(1,31)))]
    for pl,ns in phs:
        y=x[x.밤.isin(ns)]; e=y.예측-y.정답
        rows.append((w,L,st,se,pl,m,1-(e**2).sum()/((y.정답-y.정답.mean())**2).sum(),np.sqrt((e**2).mean()),e.mean()))
R=pd.DataFrame(rows,columns=['구간','길이','시작','시험','단계','모델','R2','RMSE','평균차이'])
R.to_excel(O+'측정구간_4_7h_결과.xlsx',index=False); R.to_pickle('winST.pkl')
L=R[(R.시험=='LOCO')]; M=L.groupby(['구간','길이','시작']).R2.mean().reset_index()
print('== 길이별 최적 구간 (학습벽 교차검증 R², 5개 모델 평균)')
best={}
for Lh in [4,5,6,7,14]:
    q=M[M.길이==Lh].sort_values('R2',ascending=False); best[Lh]=q.iloc[0].구간; print(Lh,'h 최적',q.iloc[0].구간,round(q.iloc[0].R2,4),' 다음',list(zip(q.구간[1:3],q.R2[1:3].round(4))))
print('== 모델별 최적 구간 (교차검증)')
for Lh in [4,5,6,7]:
    print(Lh,'h',{m:L[(L.모델==m)&(L.길이==Lh)].sort_values('R2').iloc[-1].구간 for m in MO})
R['v']=R.R2.map('{:.3f}'.format)+' ('+R.RMSE.map('{:.3f}'.format)+')'
sel=[best[k] for k in [4,5,6,7,14]]
pd.set_option('display.width',260)
for m in MO:
    print('==',m); print(R[(R.모델==m)&R.구간.isin(sel)].pivot_table(index=['시험','단계'],columns='구간',values='v',aggfunc='first')[sel].to_string())
# 히트맵
fig,axs=plt.subplots(1,3,figsize=(18,4.8))
for ax,(se,pl,tt) in zip(axs,[('LOCO','전체','(a) Cross-validation (selection)'),('독립 10벽','전체','(b) Independent 10 walls (check)'),('VOLTRA 비난방','안정','(c) Non-heating, stabilized (check)')]):
    q=R[(R.시험==se)&(R.단계==pl)&(R.길이<14)].groupby(['길이','시작']).R2.mean().unstack()
    im=ax.imshow(q.values,aspect='auto',cmap='viridis'); ax.set_yticks(range(len(q.index))); ax.set_yticklabels([f'{i} h' for i in q.index])
    ax.set_xticks(range(len(q.columns))); ax.set_xticklabels([f'{(18+c)%24:02d}' for c in q.columns]); ax.set_xlabel('Start hour'); r14=R[(R.시험==se)&(R.단계==pl)&(R.길이==14)].R2.mean(); ax.set_title(tt+f'   [14 h (18–07): {r14:.3f}]',loc='left',fontsize=13)
    for i in range(q.shape[0]):
        for j in range(q.shape[1]):
            v=q.values[i,j]
            if not np.isnan(v): ax.text(j,i,f'{v:.3f}',ha='center',va='center',fontsize=8.5,color='w' if v<np.nanmean(q.values) else 'k')
    plt.colorbar(im,ax=ax,fraction=0.04,label='Mean R² (5 models)')
fig.suptitle('Night window sensitivity, no correction, trained VOLTRA 20 °C (mean R² of 5 models)',fontsize=14); fig.tight_layout()
fig.savefig(O+'측정구간_4_7h_히트맵.png',dpi=300)
