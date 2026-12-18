"""나눠쓰기 S: 표면온도를 옮김. 입력 = [18~21시 ΔT 평균, 04~07시 ΔTs 평균]. 사전등록: 결과_상이동/표면옮기기_PREREG.txt"""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A_=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g'); sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g/v2')
from zoo import *
import lagC
D=10; IS=lagC.IX(D); IT=IS-D        # IS: 04~07시(표면), IT: 18~21시(온도차)
def feat(c,r): dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]; return np.c_[dT[IT].mean(1),dTs[IS].mean(1)]
name=A_[1]; rows=[]
RT={s:lagC.rep(VD['normal'][s],IS) for s in TRAIN}; RX={s:lagC.rep(VD['test'][s],IS) for s in TEST}
FN={s:feat(VD['normal'][s],RT[s]) for s in TRAIN}
for s in TRAIN:
    tr=[x for x in TRAIN if x!=s]; m=MODELS[name]().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
    for se,c,r in [('LOCO',VD['normal'][s],RT[s]),('VOLTRA 비난방',VD['nh'][s],RT[s])]+[(f'모사 {l} ℃ LOCO',EM[(s,l)],lagC.rep(EM[(s,l)],IS)) for l in [18,22]]:
        for n,p in enumerate(m.predict(feat(c,r))): rows.append((name,'S',se,s,n+1,PSI[s],p))
m=MODELS[name]().fit(np.vstack([FN[x] for x in TRAIN]),np.repeat([PSI[x] for x in TRAIN],30))
for s in TEST:
    for n,p in enumerate(m.predict(feat(VD['test'][s],RX[s]))): rows.append((name,'S','독립 10벽',s,n+1,PSI[s],p))
pd.DataFrame(rows,columns=['모델','방법','시험','벽','밤','정답','예측']).to_pickle(f'lagS_{name}.pkl'); print(name,'done')
