import sys; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
import paper2 as P, pandas as pd, numpy as np
from sklearn.metrics import r2_score
N='VOLTRA 20 ℃만'; L=[]
for c,m in [('SVR','SVR'),('ANN','ANN(MLP)'),('RF','Random forest'),('KNN3','KNN'),('2차다항','Regression')]:
    d=pd.read_pickle(P.G+f'v20nh_{c}.pkl'); d['모델']=m; d['τ']='벽별 τ(20℃ 30일)'; d['학습']=N; d['구간']='14h'; d['검증']='비난방 (VOLTRA)'; L.append(d)
P.ALL=pd.concat(L); P.TAG['벽별 τ(20℃ 30일)']='tauWall20'; P.TRN[N]='trainVOLTRA20'
P.O='/home/user/seoyoon/시정수_보정_정리/결과_두트랙비교/트랙2_벽별τ/'
P.phase('벽별 τ(20℃ 30일)','14h',N,[('SVR','SVR'),('ANN','ANN(MLP)'),('RF','Random forest'),('KNN (k = 3)','KNN')],'SVR_ANN_RF_KNN')
rows=[]
for m,d in P.ALL.groupby('모델'):
    for pl,ns in P.PH+[('비난방 전체',list(range(30)))]:
        x=d[d.밤.isin(ns)]; e=x.예측-x.정답; rows.append((m,pl,r2_score(x.정답,x.예측),np.sqrt((e**2).mean()),e.mean()))
R=pd.DataFrame(rows,columns=['모델','단계','R2','RMSE','평균차이']); print(R.round(4).to_string())
R.to_excel(P.O+'비난방_단계별_벽별τ20C30일.xlsx',index=False)
