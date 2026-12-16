"""하룻밤(14 h)만으로 τ 고르기: 그 밤 시간별 보정 비율 ΔTs/(Ti-EMA_τ(To))의 변동계수 최소. 외기 과거 기록은 사용(기상청). Ψ 안 씀."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf, pick, TAUS
from sklearn.metrics import r2_score
win='14h'; I=idx(win)
def feats(c):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]
    EM_={t:emaf(c['Tout'],t) for t in TAUS}
    Q=np.array([(dTs/(c['Tin']-EM_[t]))[I] for t in TAUS])      # τ × 밤 × 시간
    cv=Q.std(2)/Q.mean(2); best=np.array(TAUS)[cv.argmin(0)]   # 밤마다 τ
    f1=np.array([(dTs*dT/(c['Tin']-EM_[t]))[I[n]].mean() for n,t in enumerate(best)])
    tw=pick(c,win); fw=(dTs*dT/(c['Tin']-EM_[tw]))[I].mean(1); f24=(dTs*dT/(c['Tin']-EM_[24]))[I].mean(1)
    return dT[I].mean(1),dict(one=f1,wall=fw,t24=f24),best,tw
F={}
for s in TRAIN: F[(s,'N')]=feats(VD['normal'][s]); F[(s,'H')]=feats(VD['nh'][s])
for s in TEST: F[(s,'T')]=feats(VD['test'][s])
B=np.array([F[(s,'N')][2] for s in TRAIN]); TW=np.array([F[(s,'N')][3] for s in TRAIN])
print('30일 τ 범위',TW.min(),TW.max()); print('하룻밤 τ: 벽마다 밤 30개 중앙값',np.median(B,1)); print('하룻밤 τ 전체 분위 5/25/50/75/95',np.percentile(B,[5,25,50,75,95]))
print('하룻밤 τ가 4 또는 120(경계)인 비율',((B==4)|(B==120)).mean().round(3))
X=lambda s,k,m: np.c_[F[(s,k)][0],F[(s,k)][1][m]]
rows=[]
for name in A[1:]:
    for m in ['t24','wall','one']:
        P={'H':[],'N':[]}
        for s in TRAIN:
            tr=[x for x in TRAIN if x!=s]; mod=MODELS[name]().fit(np.vstack([X(x,'N',m) for x in tr]),np.repeat([PSI[x] for x in tr],30))
            for k in 'HN': P[k]+= [(n,PSI[s],p) for n,p in enumerate(mod.predict(X(s,k,m)))]
        mod=MODELS[name]().fit(np.vstack([X(x,'N',m) for x in TRAIN]),np.repeat([PSI[x] for x in TRAIN],30))
        T=[(PSI[s],p) for s in TEST for p in mod.predict(X(s,'T',m))]
        h=np.array(P['H']); n_=np.array(P['N']); T=np.array(T)
        ph=lambda nn: r2_score(h[np.isin(h[:,0],nn),1],h[np.isin(h[:,0],nn),2])
        rows.append((name,m,r2_score(n_[:,1],n_[:,2]),r2_score(T[:,0],T[:,1]),r2_score(h[:,1],h[:,2]),ph([0,1]),ph([2]),ph(range(3,30))))
    print(name,flush=True)
pd.DataFrame(rows,columns=['모델','τ','LOCO V20','독립 V10','비난방 전체','난방전','난방직후','안정']).to_pickle(G+f'tau1n_{"_".join(A[1:])}.pkl')
print(pd.DataFrame(rows,columns=['모델','τ','LOCO V20','독립 V10','비난방 전체','난방전','난방직후','안정']).round(3).to_string())
