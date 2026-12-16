"""열용량 변화 시험, 두 트랙 비교. 사전 기준: heatcap2_PREREG.txt
트랙 1: τ 22 h 고정(학습, 시험 모두). 트랙 2: 벽별 τ(학습 벽은 자기 VOLTRA 30일, 시험 벽은 자기 30일 데이터, 4~120 h)."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf, pick
from sklearn.metrics import r2_score
from sklearn.ensemble import ExtraTreesRegressor
win='14h'; I=idx(win)
H=pd.read_pickle(G+'emu_hc.pkl'); H.update(pd.read_pickle(G+'emu_hc3.pkl'))
TW=[pick(VD['normal'][s],win) for s in TRAIN]; T0=float(np.median(TW)); assert T0==22
FS=[0.5,0.8,0.9,1,1.1,1.2,2,4]; TE=[s for s in TEST if (s,20) in EM]
def D(s,f): return EM[(s,20)] if f==1 else H[(s,f)]
TX=list(range(4,402,2))
def pickx(c):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]; b=None
    for t in TX:
        q=(dTs*dT/(c['Tin']-emaf(c['Tout'],t)))[I].mean(1)/dT[I].mean(1); cv=q.std()/q.mean()
        if b is None or cv<b[1]: b=(t,cv)
    return b[0]
def F(c,t):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]
    if t: dTs=dTs*dT/(c['Tin']-emaf(c['Tout'],t))
    return np.c_[dT[I].mean(1),dTs[I].mean(1)]
TAUW={(f,s):pick(D(s,f),win) for f in FS for s in TRAIN+TE}
TAUX={(4,s):pickx(D(s,4)) for s in TRAIN+TE}
TR=pd.DataFrame([(f,s,'학습' if s in TRAIN else '독립',t) for (f,s),t in TAUW.items()],columns=['밀도배','벽','구분','벽별τ'])
print(TR.groupby('밀도배').벽별τ.describe()[['min','25%','50%','75%','max']].to_string(),flush=True)
TRV={s:pick(VD['normal'][s],win) for s in TRAIN}
MM=dict(MODELS); MM['ET']=lambda: ExtraTreesRegressor(300,random_state=0,n_jobs=1)
rows=[]
TRACKS=[('τ 없음',lambda s:None,lambda s,f:None),('트랙1 τ 22 h',lambda s:T0,lambda s,f:T0),
        ('트랙2 벽별 τ',lambda s:TRV[s],lambda s,f:TAUW[(f,s)]),('트랙2 벽별 τ (x4는 4~400)',lambda s:TRV[s],lambda s,f:TAUX[(4,s)] if f==4 else TAUW[(f,s)])]
for mname in A[1:]:
  for tl,ftr,fte in TRACKS:
    FN={s:F(VD['normal'][s],ftr(s)) for s in TRAIN}
    Y={(g,f):[[],[]] for g in ['학습벽 LOCO','독립 9벽'] for f in FS}
    for s in TRAIN:
        tr=[x for x in TRAIN if x!=s]; m=MM[mname]().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
        for f in FS: p=m.predict(F(D(s,f),fte(s,f))); Y[('학습벽 LOCO',f)][0]+=[PSI[s]]*30; Y[('학습벽 LOCO',f)][1]+=list(p)
    m=MM[mname]().fit(np.vstack([FN[x] for x in TRAIN]),np.repeat([PSI[x] for x in TRAIN],30))
    for s in TE:
        for f in FS: p=m.predict(F(D(s,f),fte(s,f))); Y[('독립 9벽',f)][0]+=[PSI[s]]*30; Y[('독립 9벽',f)][1]+=list(p)
    for (g,f),(y,p) in Y.items():
        y=np.array(y); p=np.array(p); rows.append((mname,tl,g,f,r2_score(y,p),np.mean(p-y),np.mean(np.abs(p-y))))
  print(mname,flush=True)
R=pd.DataFrame(rows,columns=['모델','τ','검증','밀도배','R2','평균치우침','평균절대오차']); R.to_pickle(G+f'hc2_eval_{"_".join(A[1:])}.pkl'); TR.to_pickle(G+'hc2_tau.pkl')
