"""실내 18, 22 ℃ 고정 독립 검증 미리보기. 학습: VOLTRA 20 ℃ 30벽(τ 없음 / τ 22 h). 시험: 모사기 실내 18, 22 ℃ 고정(학습벽 LOCO, 독립 9벽)."""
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
T9E=sorted({k[0] for k in EM if k[0] in TEST},key=TEST.index); rows=[]
for name in A[1:]:
  for tl,t in [('τ 없음',None),('τ 22 h',22)]:
    FN={s:F(VD['normal'][s],t) for s in TRAIN}
    for s in TRAIN:
        tr=[x for x in TRAIN if x!=s]; m=MODELS[name]().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
        for l in [19,20,21]:
            for n,p in enumerate(m.predict(F(EM[(s,l)],t))): rows.append((name,tl,f'학습벽 LOCO 모사 {l} ℃',s,n,PSI[s],p))
    m=MODELS[name]().fit(np.vstack([FN[x] for x in TRAIN]),np.repeat([PSI[x] for x in TRAIN],30))
    for s in T9E:
        for l in [19,20,21]:
            for n,p in enumerate(m.predict(F(EM[(s,l)],t))): rows.append((name,tl,f'독립 9벽 모사 {l} ℃',s,n,PSI[s],p))
  print(name,flush=True)
pd.DataFrame(rows,columns=['모델','τ','검증','벽','밤','정답','예측']).to_pickle(G+f'fix1921_{name}.pkl')
