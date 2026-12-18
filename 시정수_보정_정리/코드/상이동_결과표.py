import pandas as pd, numpy as np, glob
from sklearn.metrics import r2_score
d=pd.concat([pd.read_pickle(f) for f in glob.glob('lagE_*.pkl')])
rows=[]
for (m,me,se),x in d.groupby(['모델','방법','시험']):
    phs=[('비난방 전',[1,2]),('난방 직후',[3]),('안정',list(range(4,31)))] if se=='VOLTRA 비난방' else [('전체',list(range(1,31)))]
    for pl,ns in phs:
        y=x[x.밤.isin(ns)]; e=y.예측-y.정답; rows.append((se,pl,m,me,r2_score(y.정답,y.예측),np.sqrt((e**2).mean()),e.mean()))
R=pd.DataFrame(rows,columns=['시험','단계','모델','방법','R2','RMSE','평균차이']); R.to_pickle('lagT.pkl')
R.to_excel('/home/user/seoyoon/시정수_보정_정리/결과_상이동/상이동_결과.xlsx',index=False)
pd.set_option('display.width',260)
MO=['2차다항','ANN','KNN3','RF','SVR']; ME=['τ 없음','τ22 H','τ22 N','상이동 고정','상이동 벽별']
for v in ['R2','RMSE','평균차이']:
    W=R.pivot_table(index=['시험','단계'],columns=['모델','방법'],values=v)[[(m,e) for m in MO for e in ME]]
    print('==',v)
    for m in MO: print(m); print(W[m].round(3).to_string())
W=R.pivot_table(index=['시험','단계','모델'],columns='방법',values='R2')
a=sum((W.loc[(se,'전체',m),'상이동 고정']>=W.loc[(se,'전체',m),'τ 없음']-0.01) for m in MO for se in ['LOCO']) , sum((W.loc[('독립 10벽','전체',m),'상이동 고정']>=W.loc[('독립 10벽','전체',m),'τ 없음']-0.01) for m in MO)
b=[sum(W.loc[(f'모사 {l} ℃ LOCO','전체',m),'상이동 고정']>=W.loc[(f'모사 {l} ℃ LOCO','전체',m),'τ 없음']+0.05 for m in MO) for l in [18,22]]
c=sum(W.loc[('VOLTRA 비난방','안정',m),'상이동 고정']>=W.loc[('VOLTRA 비난방','안정',m),'τ 없음']-0.02 for m in MO)
print('a LOCO,독립',a,'b 18,22',b,'c',c)
