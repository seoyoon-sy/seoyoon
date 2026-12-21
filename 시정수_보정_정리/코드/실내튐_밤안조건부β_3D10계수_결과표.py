import pandas as pd, numpy as np, glob
from sklearn.metrics import r2_score
PH={'LOCO':[('전체',range(1,31))],'독립 10벽':[('전체',range(1,31))],
    'VOLTRA 비난방':[('비난방 전',[1,2]),('난방 직후',[3]),('안정',range(4,31))],
    '새 난방 시작(모사기)':[('비난방 전',range(1,12)),('난방 직후',[12]),('안정',range(13,31))]}
def tab(d):
    rows=[]
    for (m,se),x in d.groupby(['모델','시험']):
        for pl,ns in PH[se]:
            y=x[x.밤.isin(list(ns))]; e=y.예측-y.정답
            rows.append((se,pl,m,r2_score(y.정답,y.예측),np.sqrt((e**2).mean()),e.mean()))
    return pd.DataFrame(rows,columns=['시험','단계','모델','R2','RMSE','평균차이'])
A=pd.concat([pd.read_pickle(f) for f in glob.glob('evG_*.pkl')]); A=A[A.방법=='GO']
B=pd.concat([pd.read_pickle(f) for f in glob.glob('evG3d10_*.pkl')])
a=tab(A).set_index(['시험','단계','모델']); b=tab(B).set_index(['시험','단계','모델'])
R=pd.concat({'2D 계수(0.846, 23 h)':a,'3D 10→20 계수(0.839, 22 h)':b},axis=1)
R[('차이','R2')]=R[('3D 10→20 계수(0.839, 22 h)','R2')]-R[('2D 계수(0.846, 23 h)','R2')]
R[('차이','RMSE')]=R[('3D 10→20 계수(0.839, 22 h)','RMSE')]-R[('2D 계수(0.846, 23 h)','RMSE')]
pd.set_option('display.width',300); print(R.round(4).to_string())
print('조건 걸린 밤 수 같음:', (A.sort_values(['모델','시험','벽','밤']).조건.values==B.sort_values(['모델','시험','벽','밤']).조건.values).all())
M=R.groupby(level=[0,1]).mean(); print(M.round(4).to_string())
R.to_pickle('tabG3d10.pkl')
