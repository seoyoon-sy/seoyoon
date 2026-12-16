"""VOLTRA 20 ℃만 학습, 입력 2개, τ 없음, 비난방 LOCO (v20.py의 wall과 짝)."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
win='14h'; I=idx(win)
def F(c): r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]; return np.c_[dT[I].mean(1),dTs[I].mean(1)]
FN={s:F(VD['normal'][s]) for s in TRAIN}; rows=[]
for name in A[1:]:
    for s in TRAIN:
        tr=[x for x in TRAIN if x!=s]; m=MODELS[name]().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
        for n,p in enumerate(m.predict(F(VD['nh'][s]))): rows.append((name,'none','비난방',s,n,PSI[s],p))
    pd.DataFrame([r for r in rows if r[0]==name],columns=['모델','τ','검증','벽','밤','정답','예측']).to_pickle(G+f'v20n_{name}.pkl'); print(name,flush=True)
