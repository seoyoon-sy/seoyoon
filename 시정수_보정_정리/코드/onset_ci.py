"""난방 직후 밤(밤 2) R2의 불확실성: 벽 30개를 다시 뽑는 부트스트랩(2000회, 시드 0). 학습 VOLTRA 20 ℃, LOCO. τ 없음 / 22 h / 벽별(20 ℃ 30일)."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf, pick
from sklearn.metrics import r2_score
win='14h'; I=idx(win); TV={s:pick(VD['normal'][s],win) for s in TRAIN}
def F(c,t):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]
    if t: dTs=dTs*dT/(c['Tin']-emaf(c['Tout'],t))
    return np.c_[dT[I].mean(1),dTs[I].mean(1)]
rows=[]
for name in ['RF','KNN3']:
  for tl,tf in [('τ 없음',lambda s:None),('22 h',lambda s:22),('벽별',lambda s:TV[s])]:
    FN={s:F(VD['normal'][s],tf(s)) for s in TRAIN}; y=[];p=[]
    for s in TRAIN:
        tr=[x for x in TRAIN if x!=s]; m=MODELS[name]().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
        p.append(m.predict(F(VD['nh'][s],tf(s)))[2]); y.append(PSI[s])
    y=np.array(y); p=np.array(p); rs=np.random.RandomState(0); B=[]
    for _ in range(2000):
        i=rs.randint(0,30,30); B.append(r2_score(y[i],p[i]))
    rows.append((name,tl,r2_score(y,p),*np.percentile(B,[2.5,97.5]),np.mean(p-y)))
    print(rows[-1],flush=True)
