"""외기 이력: 학습은 전체 이력(H)으로, 시험만 밤마다 18시부터(N) 보정하는 조합(M)을 기존 H, N과 비교. 벽별 τ, 22 h 고정 둘 다."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A_=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf, pick
win='14h'; I=idx(win)
TWW={s:pick(VD['normal'][s],win) for s in TRAIN}; TXW={s:pick(VD['test'][s],win) for s in TEST}
def F(c,r,t,cond):
    Ti,To=c['Tin'],c['Tout']; dT=Ti-To; dTs=c['Tp']-c['T'][:,r]
    eo=emaf(To,t)[I] if cond=='H' else np.array([emaf(To[h],t) for h in I])
    return np.c_[dT[I].mean(1),(dTs[I]*dT[I]/(Ti[I]-eo)).mean(1)]
RT={s:rep_of(VD['normal'][s],win) for s in TRAIN}; RX={s:rep_of(VD['test'][s],win) for s in TEST}
COND={'H':('H','H'),'N':('N','N'),'M':('H','N')}   # (학습, 시험)
rows=[]; name=A_[1]
for tn in ['벽별','22h']:
    TW=TWW if tn=='벽별' else {s:22 for s in TRAIN}; TX=TXW if tn=='벽별' else {s:22 for s in TEST}
    for cond,(ctr,cte) in COND.items():
        FN={s:F(VD['normal'][s],RT[s],TW[s],ctr) for s in TRAIN}
        for s in TRAIN:
            tr=[x for x in TRAIN if x!=s]; m=MODELS[name]().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
            for se,c in [('LOCO',VD['normal'][s]),('VOLTRA 비난방',VD['nh'][s])]:
                for n,p in enumerate(m.predict(F(c,RT[s],TW[s],cte))): rows.append((name,tn,cond,se,s,n+1,PSI[s],p))
        m=MODELS[name]().fit(np.vstack([FN[x] for x in TRAIN]),np.repeat([PSI[x] for x in TRAIN],30))
        for s in TEST:
            for n,p in enumerate(m.predict(F(VD['test'][s],RX[s],TX[s],cte))): rows.append((name,tn,cond,'독립 10벽',s,n+1,PSI[s],p))
pd.DataFrame(rows,columns=['모델','τ','이력','시험','벽','밤','정답','예측']).to_pickle(f'evM_{name}.pkl'); print(name,'done')
