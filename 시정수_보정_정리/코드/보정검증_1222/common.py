"""분석 1~4 공통: 저장한 모델로 예측만 한다. 학습은 fit_models.py(VOLTRA 20 ℃ 30벽)에서만 한다."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; sys.argv=['x']; G='/tmp/claude-0/s/676462878000/scratchpad/g/'; sys.path.insert(0,G)
from zoo import *
from tauwall import emaf
import joblib
from sklearn.metrics import r2_score
O=G+'bchk/'; I=idx('14h'); TAU,B0,GTH=22,0.839,2.0; MOD=['2차다항','ANN','KNN3','RF','SVR']
RT={s:rep_of(VD['normal'][s],'14h') for s in TRAIN}; RX={s:rep_of(VD['test'][s],'14h') for s in TEST}
TE9=[s for s in TEST if s!='Model A']
PH=np.array(['난방 전']*2+['난방 직후']+['안정']*27)
def nema(Ti,ti): return np.array([emaf(Ti[h],ti) for h in I])
def feat(c,r,m,b=B0,ti=TAU,To_night=None,Eo=None):
    """m: A 보정 없음, H 외기 이력(+β). To_night: 밤 ΔT에 쓰는 외기(밤x14), Eo: 외기 이력 평균(밤x14)."""
    Ti=c['Tin'][I]; To=c['Tout'][I] if To_night is None else To_night; dT=Ti-To; dTs=(c['Tp']-c['T'][:,r])[I]
    if m=='A': return np.c_[dT.mean(1),dTs.mean(1)]
    E=emaf(c['Tout'],TAU)[I] if Eo is None else Eo
    g=(Ti.max(1)-Ti[:,0])>=GTH
    D=Ti-E+np.where(g[:,None],b*(Ti-nema(c['Tin'],ti)),0.0)
    return np.c_[dT.mean(1),(dTs*dT/D).mean(1)]
def met(y,p): e=p-y; return dict(R2=r2_score(y,p),RMSE=float(np.sqrt((e**2).mean())),평균차이=float(e.mean()),n=len(y))
def load(n): return joblib.load(O+f'models_{n}.joblib')
