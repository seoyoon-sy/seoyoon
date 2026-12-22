"""2월_원인_온도차와일사_PREREG.txt."""
from an_win import *
w=slice(0,14); wdt=lambda II:(20-To[II]).mean(1); d1,d2=wdt(I),wdt(744+J); out=(d2<d1.min())|(d2>d1.max()); sun=np.array([IR[h[0]-18:h[0]].sum()/1000 for h in np.vstack([I,744+J])]); s1,s2=sun[:30],sun[30:]
def one2(n):
    rows=[]
    for d in ('지금 일사','바로잡은 일사'):
        C={s:(E9[s] if d=='바로잡은 일사' else JF(s,VD['normal' if s in TRAIN else 'test'])) for s in TRAIN+TE9}
        m=MODELS[n]().fit(np.vstack([X(C[s],RT[s],I,w,'외기 이력') for s in TRAIN]),np.concatenate([np.full(30,PSI[s]) for s in TRAIN]))
        for s in TE9:
            a,b_=X(C[s],RX[s],I,w,'외기 이력'),X(C[s],RX[s],744+J,w,'외기 이력'); r1=(a[:,1]/a[:,0]).mean(); r2=b_[:,1]/b_[:,0]; D0=a[:,0].mean()
            for k,x in (('실제 2월',b_),('A 온도차만 2월',np.c_[b_[:,0],b_[:,0]*r1]),('B 비율만 2월',np.c_[np.full(27,D0),D0*r2]),('기준: 1월 평균 온도차와 비율',np.c_[np.full(27,D0),np.full(27,D0*r1)])): rows+=[(d,k,n,s,i,bool(out[i]),PSI[s],p) for i,p in enumerate(m.predict(x))]
    return pd.DataFrame(rows,columns=['일사','입력','모델','벽','밤','범위 밖','정답','예측'])
if __name__=='__main__':
    with mp.Pool(4) as p: D=pd.concat(p.map(one2,['RF','ANN','SVR','KNN3','2차다항'],chunksize=1))
    f=lambda g:pd.Series(met(g['정답'],g['예측'])); K=[]
    for l,g in (('전체 27밤',D),('범위 안 20밤',D[~D['범위 밖']]),('범위 밖 7밤',D[D['범위 밖']])): t=g.groupby(['일사','입력','모델'],sort=False).apply(f,include_groups=False).reset_index(); t.insert(0,'밤',l); K.append(t)
    K=pd.concat(K); A=K.groupby(['일사','밤','입력'],sort=False)[['R2','RMSE','평균차이']].mean(); print(A.round(3).to_string()); print(K[K['모델']=='2차다항'].drop(columns='모델').round(3).to_string())
    v=np.mean([X(E9[s],RX[s],744+J,w,'외기 이력')[:,1]/X(E9[s],RX[s],744+J,w,'외기 이력')[:,0]/(X(E9[s],RX[s],I,w,'외기 이력')[:,1]/X(E9[s],RX[s],I,w,'외기 이력')[:,0]).mean() for s in TE9],0)
    N=pd.DataFrame({'2월 밤':range(1,28),'ΔT':d2.round(1),'범위 밖':out,'벽면 일사 kWh/m2':s2.round(2),'비율/1월 평균':v.round(2)}); print(N.to_string()); print('1월 ΔT',d1.min().round(1),d1.mean().round(1),d1.max().round(1),'2월 평균',d2.mean().round(1),'1월 일사',s1.min().round(2),s1.mean().round(2),s1.max().round(2),'2월',s2.mean().round(2)); print('1월 ΔT 15~18인 밤',int((d1<18).sum()),'상관 ΔT-일사(2월)',np.corrcoef(d2,s2)[0,1].round(2),'일사 1월 범위 안이면서 비율',v[s2<=s1.max()].mean().round(3),'밖',v[s2>s1.max()].mean().round(3),int((s2<=s1.max()).sum()))
    pd.to_pickle(dict(K=K,N=N,A=A),O+'an_split.pkl')
