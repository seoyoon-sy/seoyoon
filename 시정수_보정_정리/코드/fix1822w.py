"""실내 18, 22 ℃: 22 h 고정 vs 벽별 τ. 학습 VOLTRA 20 ℃ 30벽(벽별 τ는 자기 30일 데이터). 시험 모사기 18/20/22 ℃, 벽별 τ는 시험 데이터 자기 30일."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf, pick
win='14h'; I=idx(win)
def F(c,t):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]
    if t: dTs=dTs*dT/(c['Tin']-emaf(c['Tout'],t))
    return np.c_[dT[I].mean(1),dTs[I].mean(1)]
T9E=sorted({k[0] for k in EM if k[0] in TEST},key=TEST.index); LV=[18,20,22]
TRV={s:pick(VD['normal'][s],win) for s in TRAIN}; TT={(s,l):pick(EM[(s,l)],win) for s in TRAIN+T9E for l in LV}
pd.Series(TT).to_pickle(G+'fix1822w_tau.pkl'); rows=[]
for name in A[1:]:
  for tl,ftr,fte in [('22 h 고정',lambda s:22,lambda s,l:22),('벽별 τ',lambda s:TRV[s],lambda s,l:TT[(s,l)])]:
    FN={s:F(VD['normal'][s],ftr(s)) for s in TRAIN}
    for s in TRAIN:
        tr=[x for x in TRAIN if x!=s]; m=MODELS[name]().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
        for l in LV:
            for n,p in enumerate(m.predict(F(EM[(s,l)],fte(s,l)))): rows.append((name,tl,'학습벽 LOCO',l,s,n,PSI[s],p))
    m=MODELS[name]().fit(np.vstack([FN[x] for x in TRAIN]),np.repeat([PSI[x] for x in TRAIN],30))
    for s in T9E:
        for l in LV:
            for n,p in enumerate(m.predict(F(EM[(s,l)],fte(s,l)))): rows.append((name,tl,'독립 9벽',l,s,n,PSI[s],p))
  print(name,flush=True)
pd.DataFrame(rows,columns=['모델','τ','검증','실내','벽','밤','정답','예측']).to_pickle(G+f'fix1822w_{name}.pkl')
