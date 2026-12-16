"""측정 기간(1, 3, 7일) rolling window 시험. 학습: VOLTRA 20 ℃ 30벽, 독립: VOLTRA 10벽. 초안 방식: 밤 평균 ΔT, ΔTs를 N일 연속 평균, 시작일 하루씩 이동. τ 없음 / τ 22 h."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf
win='14h'; I=idx(win)
def F(c,t):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]
    if t: dTs=dTs*dT/(c['Tin']-emaf(c['Tout'],t))
    return np.c_[dT[I].mean(1),dTs[I].mean(1)]
def roll(X,n): return np.array([X[i:i+n].mean(0) for i in range(len(X)-n+1)])
rows=[]
for name in A[1:]:
  for tl,t in [('τ 없음',None),('τ 22 h',22)]:
    for n in [1,3,7]:
        FN={s:roll(F(VD['normal'][s],t),n) for s in TRAIN}
        for s in TRAIN:
            tr=[x for x in TRAIN if x!=s]; m=MODELS[name]().fit(np.vstack([FN[x] for x in tr]),np.concatenate([[PSI[x]]*len(FN[x]) for x in tr]))
            for k,p in enumerate(m.predict(FN[s])): rows.append((name,tl,n,'학습 (LOCO)',s,k,PSI[s],p))
        m=MODELS[name]().fit(np.vstack([FN[x] for x in TRAIN]),np.concatenate([[PSI[x]]*len(FN[x]) for x in TRAIN]))
        for s in TEST:
            for k,p in enumerate(m.predict(roll(F(VD['test'][s],t),n))): rows.append((name,tl,n,'독립 (VOLTRA 10)',s,k,PSI[s],p))
  print(name,flush=True)
pd.DataFrame(rows,columns=['모델','τ','일수','검증','벽','시작','정답','예측']).to_pickle(G+f'roll_{name}.pkl')
