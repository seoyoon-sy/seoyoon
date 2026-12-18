"""상이동 13 h, (기존 τ 22 h 코드와 같은 구조), 학습 모사기 20 ℃만 vs 18~22 ℃ (출처 모사기 통일). 시험: 모사기 LOCO 18~22, 독립 9벽 18~22, 독립 VOLTRA 10, VOLTRA 비난방 단계별."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf
sys.path.insert(0,"/tmp/claude-0/s/676462878000/scratchpad/g/v2"); from lagE import lag
win='14h'; I=idx(win); LV=[18,19,20,21,22]
def F(c,r):
    dT=c['Tin']-c['Tout']; dTs=(c['Tp']-c['T'][:,r])*dT/(c['Tin']-lag(c['Tout'],13)); return np.c_[dT[I].mean(1),dTs[I].mean(1)]
RT={s:rep_of(VD['normal'][s],win) for s in TRAIN}
T9E=sorted({k[0] for k in EM if k[0] in TEST},key=TEST.index); RX={s:rep_of(EM[(s,20)],win) for s in T9E}; RV={s:rep_of(VD['test'][s],win) for s in TEST}
FE={(s,l):F(EM[(s,l)],RT[s]) for s in TRAIN for l in LV}
rows=[]
for name in A[1:]:
    for trn,lv in [('20 ℃만',[20]),('18~22 ℃',LV)]:
        for s in TRAIN:
            tr=[x for x in TRAIN if x!=s]
            m=MODELS[name]().fit(np.vstack([FE[(x,l)] for x in tr for l in lv]),np.repeat([PSI[x] for x in tr for l in lv],30))
            for l in LV:
                for n,p in enumerate(m.predict(FE[(s,l)])): rows.append((name,trn,f'LOCO {l} ℃',s,n+1,PSI[s],p))
            for n,p in enumerate(m.predict(F(VD['nh'][s],RT[s]))): rows.append((name,trn,'VOLTRA 비난방',s,n+1,PSI[s],p))
        m=MODELS[name]().fit(np.vstack([FE[(x,l)] for x in TRAIN for l in lv]),np.repeat([PSI[x] for x in TRAIN for l in lv],30))
        for s in TEST:
            for n,p in enumerate(m.predict(F(VD['test'][s],RV[s]))): rows.append((name,trn,'독립 VOLTRA 10',s,n+1,PSI[s],p))
        for s in T9E:
            for l in LV:
                for n,p in enumerate(m.predict(F(EM[(s,l)],RX[s]))): rows.append((name,trn,f'독립 9벽 {l} ℃',s,n+1,PSI[s],p))
    print(name,flush=True)
pd.DataFrame(rows,columns=['모델','학습','검증','벽','밤','정답','예측']).to_pickle(f'lagM_{name}.pkl')
