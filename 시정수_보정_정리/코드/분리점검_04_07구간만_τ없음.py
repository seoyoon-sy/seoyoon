"""분리 점검: 04~07시 구간만 쓰고 상이동은 하지 않은 경우 (τ 없음, 04~07시). 나눠쓰기 A의 개선이 구간 때문인지 늦춤 때문인지."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A_=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g'); sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g/v2')
from zoo import *
import lagC
I=lagC.IX(10)
def feat(c,r): dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]; return np.c_[dT[I].mean(1),dTs[I].mean(1)]
rows=[]
for name in A_[1:]:
    RT={s:lagC.rep(VD['normal'][s],I) for s in TRAIN}; FN={s:feat(VD['normal'][s],RT[s]) for s in TRAIN}
    for s in TRAIN:
        tr=[x for x in TRAIN if x!=s]; m=MODELS[name]().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
        for n,p in enumerate(m.predict(feat(VD['nh'][s],RT[s]))): rows.append((name,s,n+1,PSI[s],p))
d=pd.DataFrame(rows,columns=['모델','벽','밤','정답','예측'])
for m,x in d.groupby('모델'):
    for pl,ns in [('비난방',[1,2]),('직후',[3]),('안정',list(range(4,31)))]:
        y=x[x.밤.isin(ns)]; er=y.예측-y.정답; print(m,pl,f"R2 {1-(er**2).sum()/((y.정답-y.정답.mean())**2).sum():.3f} RMSE {np.sqrt((er**2).mean()):.4f}")
