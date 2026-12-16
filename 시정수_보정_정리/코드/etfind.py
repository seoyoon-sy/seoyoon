import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score
win='14h'; I=idx(win)
def F(c,t):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]
    if t: dTs=dTs*dT/(c['Tin']-emaf(c['Tout'],t))
    return np.c_[dT[I].mean(1),dTs[I].mean(1)]
CF={'ET100':dict(n_estimators=100),'ET300':dict(n_estimators=300),'ET300 leaf5':dict(n_estimators=300,min_samples_leaf=5),'ET300 leaf10':dict(n_estimators=300,min_samples_leaf=10),'ET300 leaf20':dict(n_estimators=300,min_samples_leaf=20),'ET300 depth5':dict(n_estimators=300,max_depth=5)}
for t in [None,22]:
  FN={s:F(VD['normal'][s],t) for s in TRAIN}; FH={s:F(VD['nh'][s],t) for s in TRAIN}
  for k,cf in CF.items():
    Y={p:[[],[]] for p in 'ABCL'}
    for s in TRAIN:
        tr=[x for x in TRAIN if x!=s]; m=ExtraTreesRegressor(random_state=0,n_jobs=1,**cf).fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
        h=m.predict(FH[s]); l=m.predict(FN[s])
        for p,sl in [('A',slice(0,2)),('B',slice(2,3)),('C',slice(3,30))]: Y[p][0]+=[PSI[s]]*len(h[sl]); Y[p][1]+=list(h[sl])
        Y['L'][0]+=[PSI[s]]*30; Y['L'][1]+=list(l)
    print('τ',t,k,' 비난방 단계 R2',[round(r2_score(*Y[p]),3) for p in 'ABC'],' LOCO',round(r2_score(*Y['L']),3),flush=True)
