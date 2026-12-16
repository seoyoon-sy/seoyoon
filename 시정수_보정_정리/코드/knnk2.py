"""k 선택용 교차검증(학습 데이터만): 벽 1개 + 큰 폭 시나리오 4개 묶음을 함께 빼고 학습, 그 벽의 빠진 시나리오와 18~22 ℃로 검증."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
import heval2 as H
from zoo import *
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsRegressor
win='14h'; F=lambda s,k: H.FF(s,k,win,'wall')
KS=[1,3,5,7,10,15,20,30,50]; WS=['distance','uniform']; rows=[]
GR=[H.H2K[i::4] for i in range(4)]
for s in TRAIN:
    tr=[x for x in TRAIN if x!=s]
    for g in GR:
        lv=H.LV5+[k for k in H.H2K if k not in g]
        X=np.vstack([F(x,l) for x in tr for l in lv]); y=np.concatenate([[PSI[x]]*len(F(x,l)) for x in tr for l in lv])
        V=[(k,'벽+시나리오 제외 큰 폭') for k in g]+([(l,'LOCO 18~22 ℃ 전체') for l in H.LV5] if g is GR[0] else [])
        for w in WS:
            for k in KS:
                m=make_pipeline(MinMaxScaler(),KNeighborsRegressor(k,weights=w)).fit(X,y)
                for kk,lab in V:
                    for n,p in enumerate(m.predict(F(s,kk))): rows.append((w,k,lab,s,n,PSI[s],p))
pd.DataFrame(rows,columns=['가중','k','검증','벽','밤','정답','예측']).to_pickle(G+'knnk2.pkl'); print('done')
