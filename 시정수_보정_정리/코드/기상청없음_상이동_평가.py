"""기상청 없이 현장 18~07시 외기만으로 상이동 (사전등록: 결과_상이동/기상청없음_상이동_PREREG.txt)."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A_=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
H0=18; L=14
def IX(d): return np.array([[n*24+H0+k for k in range(d,L)] for n in range(30)])      # A: 분석 구간
IF=np.array([[n*24+H0+k for k in range(L)] for n in range(30)])                         # 14 h
def toeffA(To,d,I): return To[I-d]
def toeffB(To,d):  # 앞부분 고정
    out=[]
    for row in IF:
        h=np.maximum(row-d,row[0]); out.append(To[h])
    return np.array(out)
def rep(c,I): am=c['T'][I.ravel()].argmin(1); v,n=np.unique(am,return_counts=True); return v[n.argmax()]
def feat(c,r,meth,d):
    Ti,To=c['Tin'],c['Tout']; dT=Ti-To; dTs=c['Tp']-c['T'][:,r]
    if meth=='A': I=IX(d); x=dTs[I]*dT[I]/(Ti[I]-toeffA(To,d,I))
    else: I=IF; x=dTs[I]*dT[I]/(Ti[I]-toeffB(To,d))
    return np.c_[dT[I].mean(1),x.mean(1)]
def cv(c,meth,d):
    I=IX(d) if meth=='A' else IF; r=rep(c,I); f=feat(c,r,meth,d); q=f[:,1]/f[:,0]; return q.std()/q.mean()
def pick(c,meth):
    ds=range(0,11) if meth=='A' else range(0,14); best=None
    for d in ds:
        v=cv(c,meth,d)
        if best is None or v<best[1]-1e-12: best=(d,v)
    return best[0]
DSEL={me:int(np.floor(np.median([pick(VD['normal'][s],me) for s in TRAIN])+0.5)) for me in ['A','B']}
if __name__=='__main__':
    name=A_[1]
    if name=='show':
        for me in ['A','B']: print(me,DSEL[me],pd.Series([pick(VD['normal'][s],me) for s in TRAIN]).value_counts().sort_index().to_dict())
        sys.exit()
    rows=[]
    for me in ['A','B']:
        d=DSEL[me]; I=IX(d) if me=='A' else IF
        RT={s:rep(VD['normal'][s],I) for s in TRAIN}; RX={s:rep(VD['test'][s],I) for s in TEST}
        FN={s:feat(VD['normal'][s],RT[s],me,d) for s in TRAIN}
        for s in TRAIN:
            tr=[x for x in TRAIN if x!=s]; m=MODELS[name]().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
            for se,c,r in [('LOCO',VD['normal'][s],RT[s]),('VOLTRA 비난방',VD['nh'][s],RT[s])]+[(f'모사 {l} ℃ LOCO',EM[(s,l)],rep(EM[(s,l)],I)) for l in [18,22]]:
                for n,p in enumerate(m.predict(feat(c,r,me,d))): rows.append((name,me,d,se,s,n+1,PSI[s],p))
        m=MODELS[name]().fit(np.vstack([FN[x] for x in TRAIN]),np.repeat([PSI[x] for x in TRAIN],30))
        for s in TEST:
            for n,p in enumerate(m.predict(feat(VD['test'][s],RX[s],me,d))): rows.append((name,me,d,'독립 10벽',s,n+1,PSI[s],p))
        print(name,me,flush=True)
    pd.DataFrame(rows,columns=['모델','방법','Δt','시험','벽','밤','정답','예측']).to_pickle(f'lagC_{name}.pkl')
