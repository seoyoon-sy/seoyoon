"""벽(측정 시계열)마다 τ: 그 시계열의 입력 온도만으로 밤 비율 ΔTs_τ/ΔT 변동계수 최소 τ 선택. 정답 Ψ는 쓰지 않음."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from scipy.signal import lfilter
WXD=pd.read_pickle(G+'emu_wx.pkl')
TAUS=list(range(4,121,2))
def emaf(x,tau):
    a=1-np.exp(-1/tau); return lfilter([a],[1,-(1-a)],x,zi=[(1-a)*x[0]])[0]
def C(s,k):
    if isinstance(k,(int,float)): return EM[(s,k)]
    if k in ('rev','perm','amp'): return WXD[(s,k)]
    return get(k,s)
TC={}; FC2={}
def pick(c,win):
    I=idx(win); r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]; best=None
    for t in TAUS:
        q=(dTs*dT/(c['Tin']-emaf(c['Tout'],t)))[I].mean(1)/dT[I].mean(1); cv=q.std()/q.mean()
        if best is None or cv<best[1]: best=(t,cv)
    return best[0]
def FW(s,k,win):
    key=(s,k,win)
    if key not in FC2:
        c=C(s,k); t=pick(c,win); TC[key]=t
        I=idx(win); r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=(c['Tp']-c['T'][:,r])*dT/(c['Tin']-emaf(c['Tout'],t))
        FC2[key]=np.c_[dT[I].mean(1),dTs[I].mean(1)]
    return FC2[key]
if __name__=='__main__':
    name=sys.argv[1]; win='14h'; rows=[]
    T9E=sorted({k[0] for k in EM if k[0] in TEST},key=TEST.index)
    for trn,lv in {'20 ℃만':[20],'18~22 ℃':LV5}.items():
        for s in TRAIN:
            tr=[x for x in TRAIN if x!=s]
            X=np.vstack([FW(x,l,win) for x in tr for l in lv]); y=np.repeat([PSI[x] for x in tr for l in lv],30)
            m=MODELS[name]().fit(X,y)
            for k,lab in [*[(x,f'LOCO {x:g} ℃') for x in LV5],('VNH','비난방 (VOLTRA)'),('rev','새 날씨 rev')]:
                for n,p in enumerate(m.predict(FW(s,k,win))): rows.append((name,trn,lab,s,n,PSI[s],p))
        X=np.vstack([FW(x,l,win) for x in TRAIN for l in lv]); y=np.repeat([PSI[x] for x in TRAIN for l in lv],30)
        m=MODELS[name]().fit(X,y)
        for s in TEST:
            for n,p in enumerate(m.predict(FW(s,'V',win))): rows.append((name,trn,'독립 (VOLTRA 10)',s,n,PSI[s],p))
        for s in T9E:
            for x in LV5:
                for n,p in enumerate(m.predict(FW(s,x,win))): rows.append((name,trn,f'독립 (모사 9) {x:g} ℃',s,n,PSI[s],p))
        print(trn,flush=True)
    pd.DataFrame(rows,columns=['모델','학습','검증','벽','밤','정답','예측']).to_pickle(G+f'tauwall_{name}.pkl')
    pd.Series(TC).to_pickle(G+f'tauwall_tau_{name}.pkl')
