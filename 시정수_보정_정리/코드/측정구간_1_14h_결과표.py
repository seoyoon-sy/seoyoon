import pandas as pd, numpy as np, glob
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Sans','axes.unicode_minus':False,'font.size':13})
O='/home/user/seoyoon/시정수_보정_정리/결과_측정구간/'
MO=['2차다항','ANN','KNN3','RF','SVR']
d=pd.concat([pd.read_pickle(f) for f in glob.glob('winS_*.pkl')+glob.glob('winS2_*.pkl')])
assert d.groupby('모델').구간.nunique().eq(105).all(), d.groupby('모델').구간.nunique()
rows=[]
for (m,w,L,st,se),x in d.groupby(['모델','구간','길이','시작','시험']):
    phs=[('비난방 전',[1,2]),('난방 직후',[3]),('안정',list(range(4,31)))] if se=='VOLTRA 비난방' else [('전체',list(range(1,31)))]
    for pl,ns in phs:
        y=x[x.밤.isin(ns)]; e=y.예측-y.정답
        rows.append((w,L,st,se,pl,m,1-(e**2).sum()/((y.정답-y.정답.mean())**2).sum(),np.sqrt((e**2).mean()),e.mean()))
R=pd.DataFrame(rows,columns=['구간','길이','시작','시험','단계','모델','R2','RMSE','평균차이'])
R.to_pickle('winST2.pkl')
R['항목']=R.시험+' / '+R.단계
K=['LOCO / 전체','독립 10벽 / 전체','VOLTRA 비난방 / 안정','VOLTRA 비난방 / 난방 직후','모사 18 ℃ LOCO / 전체','모사 22 ℃ LOCO / 전체']
W=R.pivot_table(index=['모델','구간','길이','시작'],columns='항목',values='R2')[K].reset_index()
WR=R.pivot_table(index=['모델','구간','길이','시작'],columns='항목',values='RMSE')[K].reset_index()
# (1) 5개 모델 평균
Mn=W.groupby(['구간','길이','시작'])[K].mean().reset_index()
b14=Mn[Mn.길이==14].iloc[0]
T1=[]
for Lh in range(1,15):
    q=Mn[Mn.길이==Lh].sort_values('LOCO / 전체',ascending=False).iloc[0]; T1.append(q)
T1=pd.DataFrame(T1)
# (2) 모델별: 길이별 교차검증 최고 구간
T2=[]
for m in MO:
    for Lh in range(1,15):
        q=W[(W.모델==m)&(W.길이==Lh)].sort_values('LOCO / 전체',ascending=False).iloc[0]; T2.append(q)
T2=pd.DataFrame(T2)
# (3) 모델별: 105개 중 교차검증 상위 5개 + 14 h
T3=[]
for m in MO:
    q=W[W.모델==m].sort_values('LOCO / 전체',ascending=False); q=q.assign(교차검증순위=range(1,len(q)+1))
    T3.append(pd.concat([q.head(5),q[q.길이==14]]))
T3=pd.concat(T3)
pd.set_option('display.width',300); pd.set_option('display.max_columns',20)
f=lambda t:t.round(3).to_string(index=False)
print('== (1) 5개 모델 평균 R², 길이별 교차검증 최고 구간'); print(f(T1))
print('== (2) 모델별 길이별 교차검증 최고'); print(f(T2))
print('== (3) 모델별 교차검증 상위 5 + 14 h'); print(f(T3))
with pd.ExcelWriter(O+'측정구간_1_14h_결과.xlsx') as xw:
    T1.to_excel(xw,sheet_name='5모델평균_길이별최고',index=False); T2.to_excel(xw,sheet_name='모델별_길이별최고',index=False)
    T3.to_excel(xw,sheet_name='모델별_교차검증상위5_14h',index=False); W.to_excel(xw,sheet_name='R2_전체105구간',index=False)
    WR.to_excel(xw,sheet_name='RMSE_전체105구간',index=False); R.drop(columns='항목').to_excel(xw,sheet_name='원자료_R2_RMSE_평균차이',index=False)
# 히트맵: 길이(행) × 시작 시각(열)
fig,axs=plt.subplots(3,1,figsize=(14,24))
for ax,(k,tt) in zip(axs,[('LOCO / 전체','(a) Cross-validation, 30 training walls'),('독립 10벽 / 전체','(b) Independent 10 walls (check only)'),('VOLTRA 비난방 / 안정','(c) Non-heating, stabilized nights 4–30 (check only)')]):
    q=Mn.pivot_table(index='길이',columns='시작',values=k)
    im=ax.imshow(q.values,aspect='auto',cmap='viridis'); ax.set_yticks(range(len(q.index))); ax.set_yticklabels([f'{i} h' for i in q.index])
    ax.set_xticks(range(len(q.columns))); ax.set_xticklabels([f'{(18+c)%24:02d}:00' for c in q.columns]); ax.set_xlabel('Window start'); ax.set_ylabel('Window length')
    ax.set_title(tt+f'   [14 h (18:00–07:59): {b14[k]:.3f}]',loc='left',fontsize=14)
    mid=np.nanmean(q.values)
    for i in range(q.shape[0]):
        for j in range(q.shape[1]):
            v=q.values[i,j]
            if not np.isnan(v): ax.text(j,i,f'{v:.3f}',ha='center',va='center',fontsize=9,color='w' if v<mid else 'k')
    plt.colorbar(im,ax=ax,fraction=0.03,label='Mean R² (5 models)')
fig.suptitle('Night window sensitivity (all windows inside 18:00–07:59), no correction,\ntrained on VOLTRA 20 °C, mean R² of 5 models',fontsize=15); fig.tight_layout(rect=(0,0,1,0.975))
fig.savefig(O+'측정구간_1_14h_히트맵.png',dpi=200)
