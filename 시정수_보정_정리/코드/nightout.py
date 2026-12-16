"""밤 번호 외우기 확인. VOLTRA 20 ℃. (A) 기존 LOCO: 벽만 빼기. (B) 벽 + 밤 묶음(10밤) 함께 빼기: 시험 밤은 어떤 벽으로도 학습 안 함."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score
win='14h'; I=idx(win); MK=dict(MODELS); MK['ET']=lambda: ExtraTreesRegressor(300,random_state=0,n_jobs=1)
def F(c,t):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]
    if t: dTs=dTs*dT/(c['Tin']-emaf(c['Tout'],t))
    return np.c_[dT[I].mean(1),dTs[I].mean(1)]
B=[np.arange(0,10),np.arange(10,20),np.arange(20,30)]; rows=[]
for name in A[1:]:
  for t in [None,22]:
    FN={s:F(VD['normal'][s],t) for s in TRAIN}; YA=[[],[]]; YB=[[],[]]
    for s in TRAIN:
        tr=[x for x in TRAIN if x!=s]
        m=MK[name]().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30)); p=m.predict(FN[s]); YA[0]+=[PSI[s]]*30; YA[1]+=list(p)
        for b in B:
            keep=np.setdiff1d(np.arange(30),b)
            m=MK[name]().fit(np.vstack([FN[x][keep] for x in tr]),np.repeat([PSI[x] for x in tr],len(keep)))
            p=m.predict(FN[s][b]); YB[0]+=[PSI[s]]*len(b); YB[1]+=list(p)
    rows.append((name,'τ 없음' if t is None else 'τ 22 h',r2_score(*YA),r2_score(*YB)))
  print(name,flush=True)
R=pd.DataFrame(rows,columns=['모델','τ','A 벽만 뺌','B 벽+밤 뺌']); R['떨어진 폭']=R['A 벽만 뺌']-R['B 벽+밤 뺌']; R.to_pickle(G+'nightout.pkl'); print(R.round(3).to_string())
