"""학습: 벽별 τ(30일 기록). 검증 벽: 그 밤 14 h만으로 τ(시간별 보정 비율 CV 최소) 또는 24 h 고정 또는 30일 벽별 τ(참고). Ψ 안 씀."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
import tau1n_lib as L
from sklearn.metrics import r2_score
F=L.F; X=lambda s,k,m: np.c_[F[(s,k)][0],F[(s,k)][1][m]]; rows=[]
for name in A[1:]:
    for m in ['one','t24','wall']:
        P={'H':[],'N':[]}
        for s in TRAIN:
            tr=[x for x in TRAIN if x!=s]; mod=MODELS[name]().fit(np.vstack([X(x,'N','wall') for x in tr]),np.repeat([PSI[x] for x in tr],30))
            for k in 'HN': P[k]+=[(n,PSI[s],p) for n,p in enumerate(mod.predict(X(s,k,m)))]
        mod=MODELS[name]().fit(np.vstack([X(x,'N','wall') for x in TRAIN]),np.repeat([PSI[x] for x in TRAIN],30))
        T=np.array([(PSI[s],p) for s in TEST for p in mod.predict(X(s,'T',m))]); h=np.array(P['H']); n_=np.array(P['N'])
        ph=lambda nn: r2_score(h[np.isin(h[:,0],nn),1],h[np.isin(h[:,0],nn),2])
        rows.append((name,m,r2_score(n_[:,1],n_[:,2]),r2_score(*T.T),r2_score(h[:,1],h[:,2]),ph([0,1]),ph([2]),ph(range(3,30))))
    print(name,flush=True)
R=pd.DataFrame(rows,columns=['모델','검증 τ','LOCO V20','독립 V10','비난방 전체','난방전','난방직후','안정']); R.to_pickle(G+'tau1m.pkl'); print(R.round(3).to_string())
