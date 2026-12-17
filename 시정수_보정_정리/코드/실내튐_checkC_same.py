"""실내 튐 보정(C)이 실내온도 일정 데이터의 입력과 성능을 바꾸지 않는지 확인: 학습벽 LOCO(VOLTRA 20 ℃), 독립 VOLTRA 10벽, 모사기 18/22 ℃."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf, pick
from sklearn.metrics import r2_score
O='/tmp/claude-0/s/676462878000/scratchpad/g/step/'
win='14h'; I=idx(win); FIT=pd.read_pickle(O+'fit30.pkl'); MB,MT=FIT.β.median(),int(FIT.τ_i.median())
def F(c,s,mode,tau):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]; D=c['Tin']-emaf(c['Tout'],tau)
    if mode=='C':
        b,ti=(FIT.loc[s,'β'],int(FIT.loc[s,'τ_i'])) if s in FIT.index else (MB,MT)
        D=D+b*(c['Tin']-emaf(c['Tin'],ti))
    return np.c_[dT[I].mean(1),(dTs*dT/D)[I].mean(1)]
T9E=sorted({k[0] for k in EM if k[0] in TEST},key=TEST.index)
sets=[('학습벽 LOCO VOLTRA 20',[(s,VD['normal'][s]) for s in TRAIN]),('독립 VOLTRA 10',[(s,VD['test'][s]) for s in TEST]),
      ('모사기 18 ℃',[(s,EM[(s,18)]) for s in TRAIN+T9E]),('모사기 22 ℃',[(s,EM[(s,22)]) for s in TRAIN+T9E])]
mx=0
for lab,L in sets:
    for s,c in L:
        tau=pick(VD['normal'][s],win) if s in TRAIN else pick(c,win) if lab=='독립 VOLTRA 10' else pick(EM[(s,20)],win)
        a=F(c,s,'A',tau); b=F(c,s,'C',tau); mx=max(mx,np.abs(a-b).max())
    print(lab,'입력 최대 차이',np.abs(a-b).max())
print('전체 입력 최대 차이',mx)
TV={s:pick(VD['normal'][s],win) for s in TRAIN}; TT={s:pick(VD['test'][s],win) for s in TEST}
for name in ['RF','KNN3']:
    for mode in ['A','C']:
        FN={s:F(VD['normal'][s],s,mode,TV[s]) for s in TRAIN}; y=[];p=[]
        for s in TRAIN:
            tr=[x for x in TRAIN if x!=s]; m=MODELS[name]().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30)); y+= [PSI[s]]*30; p+=list(m.predict(FN[s]))
        m=MODELS[name]().fit(np.vstack([FN[x] for x in TRAIN]),np.repeat([PSI[x] for x in TRAIN],30)); y2=[];p2=[]
        for s in TEST: y2+=[PSI[s]]*30; p2+=list(m.predict(F(VD['test'][s],s,mode,TT[s])))
        print(name,mode,'LOCO R2 %.4f'%r2_score(y,p),'독립 10벽 R2 %.4f'%r2_score(y2,p2))
