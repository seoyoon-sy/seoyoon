"""높은 Ψ 8벽, 비난방 VOLTRA LOCO. 학습: VOLTRA(엑셀) 20 ℃ 고정만, 입력 2개, τ 없음 / 벽별 τ. 시간별 예측 포함."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf, pick
win='14h'; I=idx(win); name=A[1]
def raw(c,mode):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]; t=None
    if mode=='wall': t=pick(c,win); dTs=dTs*dT/(c['Tin']-emaf(c['Tout'],t))
    return np.c_[dT,dTs],t
def night(H): return np.c_[H[:,0][I].mean(1),H[:,1][I].mean(1)]
W8=sorted(TRAIN,key=lambda s:PSI[s])[-8:]; out=[]
for mode,lab in [('none','τ 없음'),('wall','벽별 τ')]:
    F={s:night(raw(VD['normal'][s],mode)[0]) for s in TRAIN}
    for s in W8:
        tr=[x for x in TRAIN if x!=s]; X=np.vstack([F[x] for x in tr]); y=np.repeat([PSI[x] for x in tr],30)
        m=MODELS[name]().fit(X,y); H,t=raw(VD['nh'][s],mode)
        out.append(dict(모델=name,구간=win,τ='per',학습=lab,벽=s,정답=PSI[s],τ값=t,밤=m.predict(night(H)),시간=m.predict(H)))
pd.to_pickle(out,G+f'hi8v_{name}.pkl'); print(name)
