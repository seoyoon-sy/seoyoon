"""VOLTRA 20 ℃로만 학습(30벽). 모사기 18/19/20/21/22 ℃ 고정은 검증에만 사용. τ = 학습 벽별 τ 중앙값."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf, pick
from sklearn.metrics import r2_score
from sklearn.ensemble import ExtraTreesRegressor
win='14h'; I=idx(win)
TW=[pick(VD['normal'][s],win) for s in TRAIN]; T0=float(np.median(TW)); print('τ',T0)
def F(c,t):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]
    if t: dTs=dTs*dT/(c['Tin']-emaf(c['Tout'],t))
    return np.c_[dT[I].mean(1),dTs[I].mean(1)]
MM=dict(MODELS); MM['ET']=lambda: ExtraTreesRegressor(300,random_state=0,n_jobs=1)
TE=[s for s in TEST if (s,20) in EM]; print('독립 벽',len(TE))
TEMPS=[18,19,20,21,22]; rows=[]
for c in ['2차다항','RF','KNN3','ET','ANN','SVR']:
  for t in [None,T0]:
    FN={s:F(VD['normal'][s],t) for s in TRAIN}; Y={(g,T):[[],[]] for g in ['학습벽 LOCO','독립 9벽'] for T in TEMPS}
    for s in TRAIN:
        tr=[x for x in TRAIN if x!=s]; m=MM[c]().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
        for T in TEMPS: p=m.predict(F(EM[(s,T)],t)); Y[('학습벽 LOCO',T)][0]+=[PSI[s]]*len(p); Y[('학습벽 LOCO',T)][1]+=list(p)
    m=MM[c]().fit(np.vstack([FN[x] for x in TRAIN]),np.repeat([PSI[x] for x in TRAIN],30))
    for s in TE:
        for T in TEMPS: p=m.predict(F(EM[(s,T)],t)); Y[('독립 9벽',T)][0]+=[PSI[s]]*len(p); Y[('독립 9벽',T)][1]+=list(p)
    for (g,T),(y,p) in Y.items():
        y=np.array(y); p=np.array(p); rows.append((c,'τ 없음' if t is None else f'τ {T0:g} h',g,T,r2_score(y,p),np.mean(p-y),np.mean(np.abs(p-y))))
  print(c,flush=True)
R=pd.DataFrame(rows,columns=['모델','τ','검증','실내 ℃','R2','평균치우침','평균절대오차']); R.to_pickle(G+'fixtemp.pkl')
for g in ['학습벽 LOCO','독립 9벽']:
    print('==',g); print(R[R.검증==g].pivot_table(index=['τ','모델'],columns='실내 ℃',values='R2',sort=False).round(3).to_string())
    print(R[R.검증==g].pivot_table(index=['τ','모델'],columns='실내 ℃',values='평균치우침',sort=False).round(4).to_string())
