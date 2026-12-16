"""KNN 이웃 수 k 민감도. 학습 VOLTRA 20 ℃ 30벽, τ 없음 / τ 22 h. 검증: LOCO, 독립 VOLTRA 10, 비난방 3단계, 모사기 18/22 ℃ 독립 9, 열용량 x0.8/x1.2 독립 9."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score
win='14h'; I=idx(win); H=pd.read_pickle(G+'emu_hc3.pkl')
def F(c,t):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]
    if t: dTs=dTs*dT/(c['Tin']-emaf(c['Tout'],t))
    return np.c_[dT[I].mean(1),dTs[I].mean(1)]
T9E=sorted({k[0] for k in EM if k[0] in TEST},key=TEST.index); rows=[]
for k in [int(x) for x in A[1:]]:
  M=lambda: make_pipeline(MinMaxScaler(),KNeighborsRegressor(k,weights='distance'))
  for tl,t in [('τ 없음',None),('τ 22 h',22)]:
    FN={s:F(VD['normal'][s],t) for s in TRAIN}; Y={}
    def add(g,y,p): Y.setdefault(g,[[],[]]); Y[g][0]+=list(y); Y[g][1]+=list(p)
    for s in TRAIN:
        tr=[x for x in TRAIN if x!=s]; m=M().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
        add('교차검증 (LOCO)',[PSI[s]]*30,m.predict(FN[s]))
        h=m.predict(F(VD['nh'][s],t))
        for g,sl in [('비난방: 난방 전',slice(0,2)),('비난방: 난방 직후',slice(2,3)),('비난방: 안정',slice(3,30))]: add(g,[PSI[s]]*len(h[sl]),h[sl])
    m=M().fit(np.vstack([FN[x] for x in TRAIN]),np.repeat([PSI[x] for x in TRAIN],30))
    for s in TEST: add('독립 VOLTRA 10벽',[PSI[s]]*30,m.predict(F(VD['test'][s],t)))
    for s in T9E:
        for l in [18,22]: add(f'실내 {l} ℃ (독립 9벽)',[PSI[s]]*30,m.predict(F(EM[(s,l)],t)))
        for f in [0.8,1.2]: add(f'열용량 x{f} (독립 9벽)',[PSI[s]]*30,m.predict(F(H[(s,f)],t)))
    for g,(y,p) in Y.items(): y=np.array(y); p=np.array(p); rows.append((k,tl,g,r2_score(y,p),np.mean(p-y),np.mean(np.abs(p-y)/y)*100))
  print(k,flush=True)
pd.DataFrame(rows,columns=['k','τ','검증','R2','평균차이','MAPE']).to_pickle(G+f'knnk_{"_".join(A[1:])}.pkl')
