"""KNN 이웃 수 민감도. 학습: 18~22 ℃ 고정 + 큰 폭 난방 16개, 입력 3개, 벽별 τ. 다른 설정은 KNN3와 같음(MinMaxScaler)."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
import heval2 as H
from zoo import *
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsRegressor
win='14h'; mode='wall'; lv=H.LV5+H.H2K
assert all(k not in ('VNH','V','nh') for k in lv)
F=lambda s,k: H.FF(s,k,win,mode)
KS=[70,100,150]; WS=['distance','uniform']; rows=[]
T9E=sorted({k[0] for k in EM if k[0] in TEST},key=TEST.index)
for s in TRAIN:
    tr=[x for x in TRAIN if x!=s]
    X=np.vstack([F(x,l) for x in tr for l in lv]); y=np.concatenate([[PSI[x]]*len(F(x,l)) for x in tr for l in lv])
    V=[(l,'LOCO 18~22 ℃ 전체') for l in H.LV5]+[(k,'LOCO 큰 폭 난방') for k in H.H2K]+[('VNH','비난방 (VOLTRA)'),('rev','새 날씨 rev')]
    for w in WS:
        for k in KS:
            m=make_pipeline(MinMaxScaler(),KNeighborsRegressor(k,weights=w)).fit(X,y)
            for kk,lab in V:
                for n,p in enumerate(m.predict(F(s,kk))): rows.append((w,k,lab,s,n,PSI[s],p))
    print(s,flush=True)
X=np.vstack([F(x,l) for x in TRAIN for l in lv]); y=np.concatenate([[PSI[x]]*len(F(x,l)) for x in TRAIN for l in lv])
for w in WS:
    for k in KS:
        m=make_pipeline(MinMaxScaler(),KNeighborsRegressor(k,weights=w)).fit(X,y)
        for s in TEST:
            for n,p in enumerate(m.predict(F(s,'V'))): rows.append((w,k,'독립 (VOLTRA 10)',s,n,PSI[s],p))
        for s in T9E:
            for x in H.LV5:
                for n,p in enumerate(m.predict(F(s,x))): rows.append((w,k,'독립 (모사 9) 18~22 ℃ 전체',s,n,PSI[s],p))
pd.DataFrame(rows,columns=['가중','k','검증','벽','밤','정답','예측']).to_pickle(G+'knnkb.pkl'); print('done')
