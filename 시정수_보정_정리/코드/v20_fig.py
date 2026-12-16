import sys; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
import paper2 as P, pandas as pd, os
G=P.G; L=[]; N='VOLTRA 20 ℃만'
for c in ['2차다항','RF','KNN3','ANN','SVR']:
    d=pd.read_pickle(G+f'v20_{c}.pkl'); d=d[d.τ=='wall'].copy(); d['τ']='벽별 τ'; d['학습']=N; d['구간']='14h'; L.append(d)
P.ALL=pd.concat(L); P.TAG['벽별 τ']='tauWall'; P.TRN[N]='trainVOLTRA20'
VS={'LOCO VOLTRA 20 ℃':'LOCO_VOLTRA20C','독립 VOLTRA 10':'Independent_VOLTRA10','LOCO 모사 18~22':'LOCO_emu18-22C_all'}
P.VAL.update(VS); P.O='/home/user/seoyoon/논문그림_실내온도18_22/VOLTRA20학습_벽별시정수/'; os.makedirs(P.O,exist_ok=True)
for v in VS: P.parity5('벽별 τ','14h',N,v)
print(pd.DataFrame(P.STATS).to_string())
