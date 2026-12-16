"""학습: VOLTRA(엑셀) 실내 20 ℃ 고정 30벽만. τ 24 h / 벽별 τ, 입력 2개. 검증: VOLTRA 20 LOCO, 모사기 18~22 LOCO(출처 다름), VOLTRA 10, 모사 9, 비난방."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf, pick
win='14h'; I=idx(win); FC={}
def C(s,k):
    if k=='VN': return VD['normal'][s]
    if k=='V': return VD['test'][s]
    if k=='VNH': return VD['nh'][s]
    return EM[(s,k)]
def FF(s,k,mode):
    if (s,k,mode) not in FC:
        c=C(s,k); r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]
        t=24 if mode=='24' else pick(c,win); dTs=dTs*dT/(c['Tin']-emaf(c['Tout'],t))
        FC[(s,k,mode)]=np.c_[dT[I].mean(1),dTs[I].mean(1)]
    return FC[(s,k,mode)]
T9E=sorted({k[0] for k in EM if k[0] in TEST},key=TEST.index); rows=[]
for name in A[1:]:
    for mode in ['24','wall']:
        for s in TRAIN:
            tr=[x for x in TRAIN if x!=s]; X=np.vstack([FF(x,'VN',mode) for x in tr]); y=np.repeat([PSI[x] for x in tr],30)
            m=MODELS[name]().fit(X,y)
            for k,lab in [('VN','LOCO VOLTRA 20 ℃'),*[(l,'LOCO 모사 18~22') for l in LV5],('VNH','비난방')]:
                for n,p in enumerate(m.predict(FF(s,k,mode))): rows.append((name,mode,lab,s,n,PSI[s],p))
        X=np.vstack([FF(x,'VN',mode) for x in TRAIN]); y=np.repeat([PSI[x] for x in TRAIN],30); m=MODELS[name]().fit(X,y)
        for s in TEST:
            for n,p in enumerate(m.predict(FF(s,'V',mode))): rows.append((name,mode,'독립 VOLTRA 10',s,n,PSI[s],p))
        for s in T9E:
            for l in LV5:
                for n,p in enumerate(m.predict(FF(s,l,mode))): rows.append((name,mode,'독립 모사9 18~22',s,n,PSI[s],p))
    print(name,flush=True)
pd.DataFrame(rows,columns=['모델','τ','검증','벽','밤','정답','예측']).to_pickle(G+f'v20_{"_".join(A[1:])}.pkl')
