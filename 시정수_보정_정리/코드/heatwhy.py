import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf
win='14h'; I=idx(win)
def F(c,t):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]
    if t: dTs=dTs*dT/(c['Tin']-emaf(c['Tout'],t))
    return np.c_[dT[I].mean(1),dTs[I].mean(1)]
for t in [None,22]:
    q=np.array([ (lambda f: f[:,1]/f[:,0])(F(VD['nh'][s],t)) for s in TRAIN])
    infl=(q[:,2]/q[:,3:].mean(1)-1)*100; pre=(q[:,:2].mean(1)/q[:,3:].mean(1)-1)*100
    print('τ',t,'난방직후 밤 비율이 안정 평균보다 몇 % 큰가: 평균',infl.mean().round(1),'범위',infl.min().round(1),infl.max().round(1),'| 난방전 밤',pre.mean().round(1))
    q0=np.array([(lambda f: f[:,1]/f[:,0])(F(VD['normal'][s],t)) for s in TRAIN]); print('   20 ℃ 고정 밤 비율 흔들림(벽별 변동계수 평균)',(q0.std(1)/q0.mean(1)).mean().round(3))
for name in ['ANN','KNN3','RF','SVR','2차다항']:
  out=[]
  for t in [None,22]:
    FN={s:F(VD['normal'][s],t) for s in TRAIN}; b=[]; sens=[]
    for s in TRAIN:
        tr=[x for x in TRAIN if x!=s]; m=MODELS[name]().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
        f=F(VD['nh'][s],t); p=m.predict(f); b.append(p[2]-PSI[s])
        base=np.median(FN[s],0); up=base*[1,1.1]; sens.append((m.predict(up[None])[0]-m.predict(base[None])[0])/PSI[s]*100)
    out.append((np.mean(b),np.mean(np.abs(b)),np.mean(sens)))
  print(name,'난방직후 평균 (예측-정답): τ없음 %.3f, τ22 %.3f | 평균 |차이| %.3f, %.3f | ΔTs 10%% 증가 시 예측 증가 %.1f%%, %.1f%%'%(out[0][0],out[1][0],out[0][1],out[1][1],out[0][2],out[1][2]))
