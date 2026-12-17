"""KNN k 민감도, 실내 18/20/22 ℃. τ: 없음 / 22 h 고정 / 벽별 τ(학습 벽은 자기 VOLTRA 30일, 시험 벽은 자기 30일). 학습 VOLTRA 20 ℃ 30벽. 시험 모사기 18/20/22 ℃ (학습벽 LOCO, 독립 9벽)."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf, pick
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score
win='14h'; I=idx(win)
def F(c,t):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]
    if t: dTs=dTs*dT/(c['Tin']-emaf(c['Tout'],t))
    return np.c_[dT[I].mean(1),dTs[I].mean(1)]
T9E=sorted({k[0] for k in EM if k[0] in TEST},key=TEST.index); LV=[18,20,22]
TRV={s:pick(VD['normal'][s],win) for s in TRAIN}; TT=pd.read_pickle(G+'fix1822w_tau.pkl').to_dict()
MODES=[('보정 없음',lambda s:None,lambda s,l:None),('22 h 고정',lambda s:22,lambda s,l:22),('벽별 τ',lambda s:TRV[s],lambda s,l:TT[(s,l)])]
rows=[]
for k in [int(x) for x in A[1:]]:
  M=lambda: make_pipeline(MinMaxScaler(),KNeighborsRegressor(k,weights='distance'))
  for tl,ftr,fte in MODES:
    FN={s:F(VD['normal'][s],ftr(s)) for s in TRAIN}; Y={}
    def add(g,y,p): Y.setdefault(g,[[],[]]); Y[g][0]+=list(y); Y[g][1]+=list(p)
    for s in TRAIN:
        tr=[x for x in TRAIN if x!=s]; m=M().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
        for l in LV: add(('학습벽 LOCO',l),[PSI[s]]*30,m.predict(F(EM[(s,l)],fte(s,l))))
    m=M().fit(np.vstack([FN[x] for x in TRAIN]),np.repeat([PSI[x] for x in TRAIN],30))
    for s in T9E:
        for l in LV: add(('독립 9벽',l),[PSI[s]]*30,m.predict(F(EM[(s,l)],fte(s,l))))
    for (g,l),(y,p) in Y.items(): y=np.array(y); p=np.array(p); rows.append((k,tl,g,l,r2_score(y,p),np.mean(p-y),np.mean(np.abs(p-y)/y)*100))
  print(k,flush=True)
pd.DataFrame(rows,columns=['k','τ','검증','실내','R2','평균차이','MAPE']).to_pickle(G+f'knnkw_{"_".join(A[1:])}.pkl')
