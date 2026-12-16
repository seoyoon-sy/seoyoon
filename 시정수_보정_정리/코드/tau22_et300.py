"""대표 시정수 = 학습 30벽(VOLTRA 20 ℃)의 벽별 τ 중앙값. 학습, 검증 모두 이 값 하나 적용. 입력 2개."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf, pick
from sklearn.metrics import r2_score, mean_squared_error
win='14h'; I=idx(win)
TW=[pick(VD['normal'][s],win) for s in TRAIN]; T0=float(np.median(TW)); print('학습 벽별 τ 중앙값',T0)
def F(c,t):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]
    if t: dTs=dTs*dT/(c['Tin']-emaf(c['Tout'],t))
    return np.c_[dT[I].mean(1),dTs[I].mean(1)]
MODELS['ET300']=lambda: __import__('sklearn.ensemble',fromlist=['x']).ExtraTreesRegressor(300,random_state=0,n_jobs=1)
LAB=[('ET300','ExtraTrees (300)')]
rows=[]
def add(name,t,val,y,p): p=np.array(p); y=np.array(y); rows.append((name,t,val,len(y),r2_score(y,p),np.sqrt(mean_squared_error(y,p)),np.mean(np.abs(p-y)/y)*100))
for c,name in LAB:
  for t in [None,T0]:
    FN={s:F(VD['normal'][s],t) for s in TRAIN}; L=[[],[]]; H={k:[[],[]] for k in ['난방 전','난방 직후','안정 난방','비난방 전체']}
    for s in TRAIN:
        tr=[x for x in TRAIN if x!=s]; m=MODELS[c]().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
        p=m.predict(FN[s]); L[0]+=[PSI[s]]*30; L[1]+=list(p)
        h=m.predict(F(VD['nh'][s],t))
        for k,nn in [('난방 전',slice(0,2)),('난방 직후',slice(2,3)),('안정 난방',slice(3,30)),('비난방 전체',slice(0,30))]:
            H[k][0]+=[PSI[s]]*len(h[nn]); H[k][1]+=list(h[nn])
    m=MODELS[c]().fit(np.vstack([FN[x] for x in TRAIN]),np.repeat([PSI[x] for x in TRAIN],30))
    T=[[],[]]
    for s in TEST: T[0]+=[PSI[s]]*30; T[1]+=list(m.predict(F(VD['test'][s],t)))
    tl='τ 없음' if t is None else f'τ {T0:g} h'
    add(name,tl,'LOCO VOLTRA 20 ℃',*L); add(name,tl,'독립 VOLTRA 10',*T)
    for k,v in H.items(): add(name,tl,'비난방 '+k if k!='비난방 전체' else k,*v)
  print(name,flush=True)
R=pd.DataFrame(rows,columns=['모델','τ','검증','n','R2','RMSE','MAPE(%)']); R.to_pickle(G+'tau22_et300.pkl')
print(R.pivot_table(index=['검증','모델'],columns='τ',values='R2',sort=False).round(3).to_string())
print(R.pivot_table(index=['검증','모델'],columns='τ',values='MAPE(%)',sort=False).round(2).to_string())
