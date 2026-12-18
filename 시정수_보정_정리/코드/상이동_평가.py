"""상이동 보정 시험 (사전등록: 결과_상이동/상이동_PREREG.txt)."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A_=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf
win='14h'; I=idx(win); DTS=list(range(0,25))
def lag(x,d): return x.copy() if d==0 else np.r_[np.full(d,x[0]),x[:-d]]
def pickL(c):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]; best=None
    for d in DTS:
        q=(dTs*dT/(c['Tin']-lag(c['Tout'],d)))[I].mean(1)/dT[I].mean(1); cv=q.std()/q.mean()
        if best is None or cv<best[1]-1e-12: best=(d,cv)
    return best[0]
DW={s:pickL(VD['normal'][s]) for s in TRAIN}; DX={s:pickL(VD['test'][s]) for s in TEST}
DF=int(np.floor(np.median(list(DW.values()))+0.5))
def F(c,r,meth,s):
    Ti,To=c['Tin'],c['Tout']; dT=Ti-To; dTs=c['Tp']-c['T'][:,r]
    if meth=='τ 없음': x=dTs[I]
    elif meth=='τ22 H': x=(dTs*dT/(Ti-emaf(To,22)))[I]
    elif meth=='τ22 N': x=dTs[I]*dT[I]/(Ti[I]-np.array([emaf(To[h],22) for h in I]))
    else:
        d=DF if meth=='상이동 고정' else (DW[s] if s in DW else DX[s]); x=(dTs*dT/(Ti-lag(To,d)))[I]
    return np.c_[dT[I].mean(1),x.mean(1)]
if __name__=='__main__':
    name=A_[1]; rows=[]
    if name=='show': print('Δt 고정',DF,'학습',sorted(DW.values()),'독립',DX); sys.exit()
    RT={s:rep_of(VD['normal'][s],win) for s in TRAIN}; RX={s:rep_of(VD['test'][s],win) for s in TEST}
    T9E=sorted({k[0] for k in EM if k[0] in TEST},key=TEST.index)
    for meth in ['τ 없음','τ22 H','τ22 N','상이동 고정','상이동 벽별']:
        FN={s:F(VD['normal'][s],RT[s],meth,s) for s in TRAIN}
        for s in TRAIN:
            tr=[x for x in TRAIN if x!=s]; m=MODELS[name]().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
            for se,c in [('LOCO',VD['normal'][s]),('VOLTRA 비난방',VD['nh'][s])]+[(f'모사 {l} ℃ LOCO',EM[(s,l)]) for l in [18,19,21,22]]:
                for n,p in enumerate(m.predict(F(c,RT[s] if se in('LOCO','VOLTRA 비난방') else rep_of(c,win),meth,s))): rows.append((name,meth,se,s,n+1,PSI[s],p))
        m=MODELS[name]().fit(np.vstack([FN[x] for x in TRAIN]),np.repeat([PSI[x] for x in TRAIN],30))
        for s in TEST:
            for n,p in enumerate(m.predict(F(VD['test'][s],RX[s],meth,s))): rows.append((name,meth,'독립 10벽',s,n+1,PSI[s],p))
        for s in T9E:
            for l in [18,22]:
                c=EM[(s,l)]
                for n,p in enumerate(m.predict(F(c,rep_of(c,win),meth,s))): rows.append((name,meth,f'모사 {l} ℃ 독립 9벽',s,n+1,PSI[s],p))
        print(name,meth,flush=True)
    pd.DataFrame(rows,columns=['모델','방법','시험','벽','밤','정답','예측']).to_pickle(f'lagE_{name}.pkl')
