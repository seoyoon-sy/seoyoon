import pandas as pd, numpy as np, glob
from sklearn.metrics import r2_score
d=pd.concat([pd.read_pickle(f) for f in glob.glob('ev_*.pkl')+glob.glob('evO_*.pkl')])
PH={'LOCO':[('전체',list(range(1,31)))],'독립 10벽':[('전체',list(range(1,31)))],
    'VOLTRA 비난방':[('비난방 전',[1,2]),('난방 직후',[3]),('안정',list(range(4,31)))],
    '새 난방 시작(모사기)':[('비난방 전',list(range(1,12))),('난방 직후',[12]),('안정',list(range(13,31)))]}
rows=[]
for (m,c,me,se),x in d.groupby(['모델','이력','방법','시험']):
    for pl,ns in PH[se]:
        y=x[x.밤.isin(ns)]; e=y.예측-y.정답; rows.append((se,pl,m,c,me,r2_score(y.정답,y.예측),np.sqrt((e**2).mean()),e.mean()))
R=pd.DataFrame(rows,columns=['시험','단계','모델','이력','방법','R2','RMSE','평균차이'])
R.to_excel('/home/user/seoyoon/시정수_보정_정리/결과_실내쪽τ/실내튐_22h고정_이력없음_결과.xlsx',index=False)
pd.set_option('display.width',250)
for c in ['N','O','H']:
    W=R[R.이력==c].pivot_table(index=['시험','단계','모델'],columns='방법',values='R2'); W['d']=W['τ22+β']-W['τ22']
    a=(W.loc[['LOCO','독립 10벽'],'d'].abs()<1e-9).all(); b=(W.loc[('새 난방 시작(모사기)','난방 직후'),'d']>=0.05).sum()>=4
    cc=all((W.loc[(se,ph),'d']>=-0.02).all() for se in ['VOLTRA 비난방','새 난방 시작(모사기)'] for ph in ['비난방 전','안정'])
    print('== 이력',c,'a',a,'b',b,'c',cc,'=>','된다' if a and b and cc else '안 된다')
    print(W.loc[['VOLTRA 비난방','새 난방 시작(모사기)']].round(3).to_string())
