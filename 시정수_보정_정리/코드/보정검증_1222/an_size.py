"""여러달_학습_PREREG.txt [추가 2]: 학습 개수를 맞춘 대조(C2)와 덜 빼기(C3)."""
from an_win import *
w=slice(0,14); II=np.vstack([I,744+J]); N=57; BL=np.array_split(np.arange(N),6); WF=[sorted(TRAIN)[k::5] for k in range(5)]
def job(a):
    n,c,h=a; Z={s:X(E9[s],RT[s],II,w,'외기 이력') for s in TRAIN}; rg=np.random.RandomState(0); L=[]
    for W in (WF if c=='C2' else [[s] for s in TRAIN]):
        for B in BL: L.append((W,B,np.setdiff1d(np.arange(N),rg.choice(np.setdiff1d(np.arange(N),B),len(B),replace=False) if c=='C2' else B)))
    rows=[]
    for W,B,k in L[h[0]::h[1]]:
        tr=[s for s in TRAIN if s not in W]; assert (c=='C2')==bool(np.isin(B,k).all()); g=MODELS[n]().fit(np.vstack([Z[s][k] for s in tr]),np.concatenate([np.full(len(k),PSI[s]) for s in tr])); rows+=[(c,n,'1월' if t<30 else '2월',int(t),s,PSI[s],p) for s in W for t,p in zip(B,g.predict(Z[s][B]))]
    return pd.DataFrame(rows,columns=['검증','모델','달','밤','벽','정답','예측'])
if __name__=='__main__':
    T_=[(n,'C3',(h,4)) for n in ('ANN','RF','SVR','KNN3','2차다항') for h in range(4)]+[(n,'C2',(0,1)) for n in MOD]
    with mp.Pool(4) as p: D=pd.concat(p.map(job,T_,chunksize=1))
    assert D.groupby(['검증','모델']).size().eq(30*57).all(); f=lambda g:pd.Series(met(g['정답'],g['예측'])); M=pd.concat([D,D.assign(달='두 달')]).groupby(['검증','달','모델'],sort=False).apply(f,include_groups=False)
    c=pd.read_pickle(O+'an_multi_cv.pkl').xs('외기 이력',level='방법'); M=pd.concat([c,M]); print(M[['R2','RMSE']].unstack('모델').round(3).to_string()); t=M.xs('두 달',level='달')['R2'].unstack('모델'); print((t.loc['CV1']-t.loc['C2']).round(3).rename('개수 몫').to_frame().join((t.loc['C2']-t.loc['CV2']).round(3).rename('처음 보는 밤 몫')).to_string()); print(M.xs('두 달',level='달')[['R2','RMSE']].groupby(level=0,sort=False).mean().round(3).to_string())
    M.round(4).reset_index().to_excel('/home/user/seoyoon/시정수_보정_정리/결과_외기조건/교차검증_학습개수_대조.xlsx',index=False)
