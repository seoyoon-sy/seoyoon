"""야간 측정 시간 단축 + 상이동 (사전등록: 결과_상이동/측정시간단축_상이동_PREREG.txt)."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A_=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
import analysis
WIN.update({'10h':(20,10),'6h':(24,6),'4h':(26,4)}); analysis.WIN.update(WIN)
WS=['14h','10h','8h','6h','4h']; DTS=list(range(0,25))
def lag(x,d): return x.copy() if d==0 else np.r_[np.full(d,x[0]),x[:-d]]
def pickL(c,win):
    I=idx(win); r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]; best=None
    for d in DTS:
        q=(dTs*dT/(c['Tin']-lag(c['Tout'],d)))[I].mean(1)/dT[I].mean(1); cv=q.std()/q.mean()
        if best is None or cv<best[1]-1e-12: best=(d,cv)
    return best[0]
DF={w:int(np.floor(np.median([pickL(VD['normal'][s],w) for s in TRAIN])+0.5)) for w in WS}
def F(c,r,meth,win):
    I=idx(win); Ti,To=c['Tin'],c['Tout']; dT=Ti-To; dTs=c['Tp']-c['T'][:,r]
    x=dTs[I] if meth=='τ 없음' else (dTs*dT/(Ti-lag(To,DF[win])))[I]
    return np.c_[dT[I].mean(1),x.mean(1)]
if __name__=='__main__':
    name=A_[1]
    if name=='show': print(DF); sys.exit()
    rows=[]
    for win in WS:
        RT={s:rep_of(VD['normal'][s],win) for s in TRAIN}; RX={s:rep_of(VD['test'][s],win) for s in TEST}
        for meth in ['τ 없음','상이동']:
            FN={s:F(VD['normal'][s],RT[s],meth,win) for s in TRAIN}
            for s in TRAIN:
                tr=[x for x in TRAIN if x!=s]; m=MODELS[name]().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
                for se,c,r in [('LOCO',VD['normal'][s],RT[s]),('VOLTRA 비난방',VD['nh'][s],RT[s])]+[(f'모사 {l} ℃ LOCO',EM[(s,l)],rep_of(EM[(s,l)],win)) for l in [18,22]]:
                    for n,p in enumerate(m.predict(F(c,r,meth,win))): rows.append((name,win,meth,se,s,n+1,PSI[s],p))
            m=MODELS[name]().fit(np.vstack([FN[x] for x in TRAIN]),np.repeat([PSI[x] for x in TRAIN],30))
            for s in TEST:
                for n,p in enumerate(m.predict(F(VD['test'][s],RX[s],meth,win))): rows.append((name,win,meth,'독립 10벽',s,n+1,PSI[s],p))
        print(name,win,flush=True)
    pd.DataFrame(rows,columns=['모델','구간','방법','시험','벽','밤','정답','예측']).to_pickle(f'lagW_{name}.pkl')
