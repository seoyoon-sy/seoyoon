"""학습 모델을 한 번만 맞춰 저장. 특징: A 보정 없음 / H 외기 이력 22 h (학습 자료는 실내 일정이라 β와 무관). 인자: 모델 이름."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A_=list(sys.argv); sys.argv=['x']; G='/tmp/claude-0/s/676462878000/scratchpad/g/'; sys.path.insert(0,G)
from zoo import *
from tauwall import emaf
import joblib
I=idx('14h'); TAU=22
RT={s:rep_of(VD['normal'][s],'14h') for s in TRAIN}
def F(c,r,m):
    Ti,To=c['Tin'],c['Tout']; dT=Ti-To; dTs=c['Tp']-c['T'][:,r]
    assert not ((Ti[I].max(1)-Ti[I][:,0])>=2).any()
    if m=='A': return np.c_[dT[I].mean(1),dTs[I].mean(1)]
    D=Ti[I]-emaf(To,TAU)[I]; return np.c_[dT[I].mean(1),(dTs[I]*dT[I]/D).mean(1)]
for s in TRAIN: assert VD['normal'][s] is not VD['nh'][s]
name=A_[1]; out={}
for m in 'AH':
    FN={s:F(VD['normal'][s],RT[s],m) for s in TRAIN}
    for s in [None]+TRAIN:
        tr=[x for x in TRAIN if x!=s]; out[(m,s)]=MODELS[name]().fit(np.vstack([FN[x] for x in tr]),np.concatenate([np.full(len(FN[x]),PSI[x]) for x in tr]))
    print(name,m,flush=True)
joblib.dump(out,G+f'bchk/models_{name}.joblib')
