import sys; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
import paper2 as P, pandas as pd, os
G=P.G; L=[]; N='VOLTRA 20 ℃만'
for c in ['2차다항','RF','KNN3','ANN','SVR']:
    d=pd.read_pickle(G+f'v22_{c}.pkl'); d=d.copy(); d['τ']='τ 22 h'; d['학습']=N; d['구간']='14h'; L.append(d)
P.ALL=pd.concat(L); P.TAG['τ 22 h']='tau22'; P.TRN[N]='trainVOLTRA20'
VS={'LOCO VOLTRA 20 ℃':'LOCO_VOLTRA20C','독립 VOLTRA 10':'Independent_VOLTRA10'}
P.VAL.update(VS); P.O='/home/user/seoyoon/시정수_보정_정리/결과_두트랙비교/트랙1_22h고정/'; os.makedirs(P.O,exist_ok=True)
for v in VS: P.parity5('τ 22 h','14h',N,v)
L=[]
for c,m in [('SVR','SVR'),('ANN','ANN(MLP)'),('RF','Random forest'),('KNN3','KNN')]:
    d=pd.read_pickle(G+f'v22_{c}.pkl'); d=d[d.검증=='비난방'].copy()
    d['모델']=m; d['τ']='τ 22 h'; d['학습']=N; d['구간']='14h'; d['검증']='비난방 (VOLTRA)'; L.append(d)
P.ALL=pd.concat(L)
P.phase('τ 22 h','14h',N,[('SVR','SVR'),('ANN','ANN(MLP)'),('RF','Random forest'),('KNN (k = 3)','KNN')],'SVR_ANN_RF_KNN')
print(pd.DataFrame(P.STATS).to_string())
