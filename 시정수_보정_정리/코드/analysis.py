import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
G='/tmp/claude-0/s/676462878000/scratchpad/g/'; S='/tmp/claude-0/s/676462878000/scratchpad/sens/'
VD=pd.read_pickle(S+'data.pkl')                # 볼트라 원자료(정상, 비난방, 독립)
EM=pd.read_pickle(G+'emu_all.pkl')             # 모사기
TRAIN=list(VD['normal']); TEST=list(VD['test']); PSI=VD['psi']; T9=[t for t in TEST if t!='Model A']
LV5=[18,19,20,21,22]; LVALL=[18,19,19.5,20,20.5,21,22]
DEP=[0,10,20,30,40,50,75,100,150,200,300,500]
WIN={'14h':(18,14),'8h':(22,8)}
def idx(win): h0,L=WIN[win]; return np.array([[n*24+h0+k for k in range(L)] for n in range(30)])
def rep_of(c,win):
    I=idx(win); am=c['T'][I.ravel()].argmin(1); v,n=np.unique(am,return_counts=True); return v[n.argmax()]
def feats(c,win):
    I=idx(win); r=rep_of(c,win)
    return np.c_[(c['Tin']-c['Tout'])[I].mean(1),(c['Tp']-c['T'][:,r])[I].mean(1)]
# 데이터셋 원천 표시: ('V',벽,'20') 볼트라 정상, ('E',벽,x) 모사기 실내 x 고정, ('VNH',벽) 볼트라 비난방(검증 전용)
def get(src,s,x=None):
    if src=='V': return VD['normal'][s] if s in VD['normal'] else VD['test'][s]
    if src=='E': return EM[(s,x)]
    if src=='VNH': return VD['nh'][s]
    raise KeyError
def fit(trainsets,win):
    assert all(k[0] in ('V','E') for k in trainsets), '비난방 데이터는 학습 금지'
    assert len({k[0] for k in trainsets})==1, '출처 혼합 금지'
    X=np.vstack([feats(get(*k),win) for k in trainsets]); y=np.repeat([PSI[k[1]] for k in trainsets],30)
    mm=MinMaxScaler().fit(X); kn=KNeighborsRegressor(n_neighbors=3,weights='distance').fit(mm.transform(X),y)
    rf=RandomForestRegressor(n_estimators=300,random_state=0,n_jobs=4).fit(X,y)
    return lambda Z:{'KNN':kn.predict(mm.transform(Z)),'RF':rf.predict(Z)}
