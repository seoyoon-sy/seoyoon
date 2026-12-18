import pandas as pd, numpy as np, glob
from sklearn.metrics import r2_score
MO=['2차다항','ANN','KNN3','RF','SVR']; WS=['14h','10h','8h','6h','4h']
d=pd.concat([pd.read_pickle(f) for f in glob.glob('lagW_*.pkl')])
rows=[]
for (m,w,me,se),x in d.groupby(['모델','구간','방법','시험']):
    phs=[('비난방 전',[1,2]),('난방 직후',[3]),('안정',list(range(4,31)))] if se=='VOLTRA 비난방' else [('전체',list(range(1,31)))]
    for pl,ns in phs:
        y=x[x.밤.isin(ns)]; e=y.예측-y.정답; rows.append((w,se,pl,m,me,r2_score(y.정답,y.예측),np.sqrt((e**2).mean()),e.mean()))
R=pd.DataFrame(rows,columns=['구간','시험','단계','모델','방법','R2','RMSE','평균차이']); R.to_pickle('lagWT.pkl')
R.to_excel('/home/user/seoyoon/시정수_보정_정리/결과_상이동/측정시간단축_상이동_결과.xlsx',index=False)
pd.set_option('display.width',260)
R['v']=R.R2.map('{:.3f}'.format)+' ('+R.RMSE.map('{:.3f}'.format)+')'
for m in MO:
    W=R[R.모델==m].pivot_table(index=['시험','단계'],columns=['방법','구간'],values='v',aggfunc='first')[[(me,w) for me in ['τ 없음','상이동'] for w in WS]]
    print('==',m); print(W.to_string())
L=R.pivot_table(index=['시험','단계','모델','방법'],columns='구간',values='R2')
for w in WS[1:]:
    a=all(sum(L.loc[(se,'전체',m,'상이동'),w]>=L.loc[(se,'전체',m,'상이동'),'14h']-0.02 for m in MO)>=4 for se in ['LOCO','독립 10벽'])
    b=sum(L.loc[('VOLTRA 비난방','안정',m,'상이동'),w]>=L.loc[('VOLTRA 비난방','안정',m,'상이동'),'14h']-0.02 for m in MO)>=4
    print(w,'a',a,'b',b,'=>','줄여도 된다' if a and b else '안 된다')
