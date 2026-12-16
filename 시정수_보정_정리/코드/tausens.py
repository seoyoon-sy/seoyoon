import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf, pick
from sklearn.metrics import r2_score
win='14h'; I=idx(win); TC=[8,12,16,20,24,30,36,48,72,120]
def pre(c):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]
    return dT[I].mean(1),{t:(dTs*dT/(c['Tin']-emaf(c['Tout'],t)))[I].mean(1) for t in TC},pick(c,win)
F={(s,'N'):pre(VD['normal'][s]) for s in TRAIN}; F.update({(s,'H'):pre(VD['nh'][s]) for s in TRAIN}); F.update({(s,'T'):pre(VD['test'][s]) for s in TEST})
X=lambda s,k,t: np.c_[F[(s,k)][0],F[(s,k)][1][t]]
rows=[]; per=[]
for name in A[1:]:
    for t in TC:
        P=[];H=[]
        for s in TRAIN:
            tr=[x for x in TRAIN if x!=s]; m=MODELS[name]().fit(np.vstack([X(x,'N',t) for x in tr]),np.repeat([PSI[x] for x in tr],30))
            p=m.predict(X(s,'N',t)); P+=[(PSI[s],q) for q in p]; h=m.predict(X(s,'H',t)); H+=[(PSI[s],q) for q in h]
            per.append((name,t,s,F[(s,'N')][2],np.mean(np.abs(h-PSI[s])/PSI[s])*100))
        m=MODELS[name]().fit(np.vstack([X(x,'N',t) for x in TRAIN]),np.repeat([PSI[x] for x in TRAIN],30))
        T=[(PSI[s],q) for s in TEST for q in m.predict(X(s,'T',t))]
        P,H,T=map(np.array,(P,H,T)); rows.append((name,t,r2_score(*P.T),r2_score(*T.T),r2_score(*H.T)))
    print(name,flush=True)
R=pd.DataFrame(rows,columns=['모델','τ','LOCO V20','독립 V10','비난방']); R.to_pickle(G+'tausens.pkl'); pd.DataFrame(per,columns=['모델','τ','벽','벽τ','MAPE비난방']).to_pickle(G+'tausens_per.pkl')
print(R.pivot_table(index='τ',columns='모델',values=['LOCO V20','독립 V10','비난방']).round(3).to_string())
