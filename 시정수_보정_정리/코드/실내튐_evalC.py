"""사전등록(실내튐보정_PREREG.txt) 4절 평가. 학습 VOLTRA 20 ℃ 30벽(벽별 τ_o). LOCO.
A = 기존 벽별 τ, C벽별 = 벽별 β, τ_i, C대표 = 학습 30벽 중앙값 β, τ_i. 시험: VOLTRA 비난방(탐색), 모사기 새 난방 시작 장면(확인)."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A_=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf, pick
O='/tmp/claude-0/s/676462878000/scratchpad/g/step/'
win='14h'; I=idx(win); TV={s:pick(VD['normal'][s],win) for s in TRAIN}
FIT=pd.read_pickle(O+'fit30.pkl'); MB,MT=FIT.β.median(),int(FIT.τ_i.median())
NEW=pd.read_pickle(O+'new30.pkl')
def F(c,s,mode):
    r=rep_of(VD['normal'][s],win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]
    D=c['Tin']-emaf(c['Tout'],TV[s])
    if mode!='A':
        b,ti=(FIT.loc[s,'β'],int(FIT.loc[s,'τ_i'])) if mode=='C벽별' else (MB,MT)
        D=D+b*(c['Tin']-emaf(c['Tin'],ti))
    return np.c_[dT[I].mean(1),(dTs*dT/D)[I].mean(1)]
for s in TRAIN:
    assert np.allclose(F(VD['normal'][s],s,'A'),F(VD['normal'][s],s,'C벽별')) and np.allclose(F(VD['normal'][s],s,'A'),F(VD['normal'][s],s,'C대표'))
rows=[]
for name in A_[1:]:
    FN={s:F(VD['normal'][s],s,'A') for s in TRAIN}
    for s in TRAIN:
        tr=[x for x in TRAIN if x!=s]; m=MODELS[name]().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
        for mode in ['A','C벽별','C대표']:
            for set_,c in [('VOLTRA 비난방',VD['nh'][s]),('새 난방 시작(모사기)',NEW[(s,'new')])]:
                for n,p in enumerate(m.predict(F(c,s,mode))): rows.append((name,mode,set_,s,n+1,PSI[s],p))
    print(name,flush=True)
pd.DataFrame(rows,columns=['모델','방법','시험','벽','밤','정답','예측']).to_pickle(O+f'evalC_{name}.pkl')
