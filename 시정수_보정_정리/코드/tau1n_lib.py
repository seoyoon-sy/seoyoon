"""하룻밤(14 h)만으로 τ 고르기: 그 밤 시간별 보정 비율 ΔTs/(Ti-EMA_τ(To))의 변동계수 최소. 외기 과거 기록은 사용(기상청). Ψ 안 씀."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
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
#print('30일 τ 범위',TW.min(),TW.max()); #print('하룻밤 τ: 벽마다 밤 30개 중앙값',np.median(B,1)); #print('하룻밤 τ 전체 분위 5/25/50/75/95',np.percentile(B,[5,25,50,75,95]))
#print('하룻밤 τ가 4 또는 120(경계)인 비율',((B==4)|(B==120)).mean().round(3))
