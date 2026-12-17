"""실내 쪽 τ 보정(방법 B) 탐색 시험. 사전등록: 시정수_보정_정리/결과_실내쪽τ/실내쪽τ_PREREG.txt
학습 VOLTRA 20 ℃ 30벽, 시험 VOLTRA 비난방 LOCO. 기존(A) vs B, 트랙 1(22 h) / 트랙 2(벽별, 20 ℃ 30일)."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf, pick
win='14h'; I=idx(win)
TV={s:pick(VD['normal'][s],win) for s in TRAIN}
def F(c,t,B):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]
    Ti=emaf(c['Tin'],t) if B else c['Tin']; den=Ti-emaf(c['Tout'],t)
    return np.c_[dT[I].mean(1),(dTs*dT/den)[I].mean(1)], den[I].min()
# 학습 입력이 A와 B에서 같은지 확인
for s in TRAIN:
    for t in [22,TV[s]]: assert np.allclose(F(VD['normal'][s],t,0)[0],F(VD['normal'][s],t,1)[0])
rows=[]; dmin=[]
for name in A[1:]:
  for tr_lab,tf in [('트랙1 22h',lambda s:22),('트랙2 벽별',lambda s:TV[s])]:
    FN={s:F(VD['normal'][s],tf(s),0)[0] for s in TRAIN}
    for s in TRAIN:
        tr=[x for x in TRAIN if x!=s]
        m=MODELS[name]().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
        for B,bl in [(0,'A 바깥쪽만'),(1,'B 실내쪽 포함')]:
            X,dm=F(VD['nh'][s],tf(s),B); dmin.append(dm)
            for n,p in enumerate(m.predict(X)): rows.append((name,tr_lab,bl,s,n,PSI[s],p))
  print(name,'분모 최소',round(min(dmin),2),flush=True)
pd.DataFrame(rows,columns=['모델','트랙','방법','벽','밤','정답','예측']).to_pickle(G+f'v20nhB_{"_".join(A[1:])}.pkl')
