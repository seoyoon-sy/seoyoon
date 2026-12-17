"""사전등록 실내튐_22h고정_이력없음_PREREG.txt 평가."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A_=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf
O='/tmp/claude-0/s/676462878000/scratchpad/g/'
win='14h'; I=idx(win); TO,TI,B=22,23,0.846
NEW=pd.read_pickle(O+'step/new30.pkl')
def F(c,r,meth,cond):
    Ti,To=c['Tin'],c['Tout']; dT=Ti-To; dTs=c['Tp']-c['T'][:,r]; out=[]
    if meth=='없음': return np.c_[dT[I].mean(1),dTs[I].mean(1)]
    if cond=='H': eo=emaf(To,TO)[I]; ei=emaf(Ti,TI)[I]
    elif cond=='O': eo=emaf(To,TO)[I]; ei=np.array([emaf(Ti[h],TI) for h in I])
    else: eo=np.array([emaf(To[h],TO) for h in I]); ei=np.array([emaf(Ti[h],TI) for h in I])
    D=Ti[I]-eo
    if meth=='τ22+β': D=D+B*(Ti[I]-ei)
    return np.c_[dT[I].mean(1),(dTs[I]*dT[I]/D).mean(1)]
RT={s:rep_of(VD['normal'][s],win) for s in TRAIN}; RX={s:rep_of(VD['test'][s],win) for s in TEST}
rows=[]
for name in A_[1:]:
    for cond in ['O']:
        for meth in ['없음','τ22','τ22+β']:
            if meth=='없음': continue
            trm='τ22' if meth=='τ22+β' else meth
            FN={s:F(VD['normal'][s],RT[s],trm,cond) for s in TRAIN}
            for s in TRAIN:
                tr=[x for x in TRAIN if x!=s]; m=MODELS[name]().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
                for se,c in [('LOCO',VD['normal'][s]),('VOLTRA 비난방',VD['nh'][s]),('새 난방 시작(모사기)',NEW[(s,'new')])]:
                    for n,p in enumerate(m.predict(F(c,RT[s],meth,cond))): rows.append((name,cond,meth,se,s,n+1,PSI[s],p))
            m=MODELS[name]().fit(np.vstack([FN[x] for x in TRAIN]),np.repeat([PSI[x] for x in TRAIN],30))
            for s in TEST:
                for n,p in enumerate(m.predict(F(VD['test'][s],RX[s],meth,cond))): rows.append((name,cond,meth,'독립 10벽',s,n+1,PSI[s],p))
    print(name,flush=True)
pd.DataFrame(rows,columns=['모델','이력','방법','시험','벽','밤','정답','예측']).to_pickle(O+f'v2/evO_{name}.pkl')
