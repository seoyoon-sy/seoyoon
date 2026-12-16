import sys; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
import paper2 as P, pandas as pd
N='VOLTRA 20 ℃만'; L=[]
for c,m in [('SVR','SVR'),('ANN','ANN(MLP)'),('RF','Random forest'),('KNN3','KNN')]:
    d=pd.read_pickle(P.G+f'v20_{c}.pkl'); d=d[(d.τ=='wall')&(d.검증=='비난방')].copy()
    d['모델']=m; d['τ']='벽별 τ'; d['학습']=N; d['구간']='14h'; d['검증']='비난방 (VOLTRA)'; L.append(d)
P.ALL=pd.concat(L); P.TAG['벽별 τ']='tauWall'; P.TRN[N]='trainVOLTRA20'
P.O='/home/user/seoyoon/논문그림_실내온도18_22/VOLTRA20학습_벽별시정수/'
P.phase('벽별 τ','14h',N,[('SVR','SVR'),('ANN','ANN(MLP)'),('RF','Random forest'),('KNN (k = 3)','KNN')],'SVR_ANN_RF_KNN')
print(pd.DataFrame(P.STATS).iloc[:,[5,6,7,8,9,10]].to_string())
