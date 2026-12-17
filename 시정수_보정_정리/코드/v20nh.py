"""비난방 단계별, 트랙 2(벽별 τ) 수정판. 학습 VOLTRA 20 ℃ 30벽(벽별 τ = 자기 20 ℃ 30일). 시험 비난방(LOCO):
τ는 비난방 데이터가 아니라 같은 벽의 20 ℃ 30일 데이터로 정한 값(설계 시뮬레이션 τ). 비난방 데이터는 τ, 학습, 스케일러에 쓰지 않음."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf, pick
win='14h'; I=idx(win)
TV={s:pick(VD['normal'][s],win) for s in TRAIN}
def F(c,t):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]
    dTs=dTs*dT/(c['Tin']-emaf(c['Tout'],t)); return np.c_[dT[I].mean(1),dTs[I].mean(1)]
FN={s:F(VD['normal'][s],TV[s]) for s in TRAIN}; rows=[]
for name in A[1:]:
    for s in TRAIN:
        tr=[x for x in TRAIN if x!=s]
        assert all(x in TRAIN for x in tr)
        m=MODELS[name]().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
        for n,p in enumerate(m.predict(F(VD['nh'][s],TV[s]))): rows.append((name,'wallN','비난방',s,n,PSI[s],p))
    print(name,flush=True)
pd.DataFrame(rows,columns=['모델','τ','검증','벽','밤','정답','예측']).to_pickle(G+f'v20nh_{"_".join(A[1:])}.pkl')
if len(A)==1:
    TN={s:pick(VD['nh'][s],win) for s in TRAIN}
    print(pd.DataFrame({'20℃30일':TV,'비난방자체':TN}).describe().round(1).to_string())
