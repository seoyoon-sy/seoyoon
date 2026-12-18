import pandas as pd, numpy as np, glob
from sklearn.metrics import r2_score
d=pd.concat([pd.read_pickle(f) for f in glob.glob('evM_*.pkl')])
PH={'LOCO':[('전체',list(range(1,31)))],'독립 10벽':[('전체',list(range(1,31)))],
    'VOLTRA 비난방':[('비난방 전',[1,2]),('난방 직후',[3]),('안정',list(range(4,31)))]}
rows=[]
for (m,t,c,se),x in d.groupby(['모델','τ','이력','시험']):
    for pl,ns in PH[se]:
        y=x[x.밤.isin(ns)]; e=y.예측-y.정답; rows.append((t,se,pl,m,c,r2_score(y.정답,y.예측),np.sqrt((e**2).mean()),e.mean()))
R=pd.DataFrame(rows,columns=['τ','시험','단계','모델','이력','R2','RMSE','평균차이'])
R.to_pickle('tabM.pkl')
pd.set_option('display.width',250)
for t in ['22h','벽별']:
  for v in ['R2','평균차이']:
    W=R[R.τ==t].pivot_table(index=['시험','단계'],columns=['모델','이력'],values=v)[[(m,c) for m in ['2차다항','ANN','KNN3','RF','SVR'] for c in ['H','N','M']]]
    print('==',t,v); print(W.round(3).to_string())
