"""날씨 일반화 시험. 학습: 모사기 실내 20 ℃ 30벽(같은 출처). 검증: LOCO 같은 날씨 / LOCO 새 날씨(rev, perm, amp; 검증 전용).
τ: 없음 / 학습 30벽 벽별 τ 중앙값(학습 자료로만 결정) / 벽별 τ(학습: 자기 모사기 20 ℃ 30일, 시험: 해당 날씨 자기 30일). 모델 5개 + ExtraTrees(기본, 300, rs 0)."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
import tauwall as TW
from tauwall import emaf, pick
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score
win='14h'; I=idx(win); MK=dict(MODELS); MK['ET']=lambda: ExtraTreesRegressor(300,random_state=0,n_jobs=1)
TC=float(np.median([pick(EM[(s,20)],win) for s in TRAIN])); print('모사기 20 ℃ 학습 벽별 τ 중앙값',TC,flush=True)
def F(c,t):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]
    if t: dTs=dTs*dT/(c['Tin']-emaf(c['Tout'],t))
    return np.c_[dT[I].mean(1),dTs[I].mean(1)]
K=['same','rev','perm','amp']; rows=[]
TWALL={(s,k):pick(EM[(s,20)] if k=='same' else TW.WXD[(s,k)],win) for s in TRAIN for k in K}
pd.Series(TWALL).to_pickle(G+'wxgen2_tau.pkl')
for name in A[1:]:
  for tl in ['τ 없음',f'τ {TC:g} h','벽별 τ']:
    tf=(lambda s,k:None) if tl=='τ 없음' else (lambda s,k:TC) if tl!='벽별 τ' else (lambda s,k:TWALL[(s,k)])
    FN={s:F(EM[(s,20)],tf(s,'same')) for s in TRAIN}; FW={(s,k):F(TW.WXD[(s,k)],tf(s,k)) for s in TRAIN for k in K[1:]}
    Y={k:[[],[]] for k in K}
    for s in TRAIN:
        tr=[x for x in TRAIN if x!=s]; m=MK[name]().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
        for k in K:
            p=m.predict(FN[s] if k=='same' else FW[(s,k)]); Y[k][0]+=[PSI[s]]*len(p); Y[k][1]+=list(p)
    for k in K:
        y,p=map(np.array,Y[k]); rows.append((name,tl,k,r2_score(y,p),np.sqrt(np.mean((p-y)**2)),np.mean(p-y),np.mean(np.abs(p-y)/y)*100))
  print(name,flush=True)
R=pd.DataFrame(rows,columns=['모델','τ','날씨','R2','RMSE','평균차이','MAPE']); R.to_pickle(G+f'wxgen2_{"_".join(A[1:])}.pkl'); print(R.round(3).to_string())
