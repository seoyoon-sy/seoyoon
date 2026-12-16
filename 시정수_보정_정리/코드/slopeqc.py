"""밤 안 시간별 비율 q=ΔTs_corr/ΔT 의 기울기(시간당, 밤평균 대비 %)가 품질 지표로 쓸모 있는지. τ 22 h, 학습 VOLTRA 20 ℃."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf
from scipy.stats import spearmanr
win='14h'; I=idx(win); T0=22
def hr(c,t):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]
    if t: dTs=dTs*dT/(c['Tin']-emaf(c['Tout'],t))
    return dT[I],dTs[I]
def slope(dT,dTs):
    q=dTs/dT; x=np.arange(q.shape[1]); b=np.polyfit(x,q.T,1)[0]; return b/q.mean(1)*100   # %/h
for t,lab in [(None,'τ 없음'),(T0,'τ 22 h')]:
    S=np.concatenate([slope(*hr(VD['normal'][s],t)) for s in TRAIN]); print(lab,'20 ℃ 고정 |기울기| 중앙값 %/h',np.median(np.abs(S)).round(3),' 90%',np.percentile(np.abs(S),90).round(3))
# 품질 지표 시험: τ22 모델 LOCO 오차와 밤 기울기 관계
def F(c): a,b=hr(c,T0); return np.c_[a.mean(1),b.mean(1)]
FN={s:F(VD['normal'][s]) for s in TRAIN}
for name in ['RF','ANN']:
  E=[];SL=[];PH=[]
  for s in TRAIN:
    tr=[x for x in TRAIN if x!=s]; m=MODELS[name]().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
    for k,c in [('V20',VD['normal'][s]),('NH',VD['nh'][s])]:
        p=m.predict(F(c)); E+=list(np.abs(p-PSI[s])/PSI[s]*100); SL+=list(np.abs(slope(*hr(c,T0)))); PH+=[k+('_heat' if (k=='NH' and n==2) else '') for n in range(30)]
  E,SL,PH=map(np.array,(E,SL,PH))
  for k in ['V20','NH']:
    mk=np.char.startswith(PH,k); rho=spearmanr(SL[mk],E[mk])[0]
    thr=np.percentile(SL[mk],80); print(name,k,'순위상관',round(rho,3),' 기울기 상위20% 밤 MAPE',E[mk&(SL>=thr)].mean().round(2),' 나머지',E[mk&(SL<thr)].mean().round(2))
  h=PH=='NH_heat'; print(name,'난방직후 밤 |기울기| 중앙값',np.median(SL[h]).round(3),' 다른 비난방 밤',np.median(SL[(PH=='NH')]).round(3))
