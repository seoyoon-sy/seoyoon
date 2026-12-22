"""여러달_학습_PREREG.txt 추가: 학습 30벽 교차검증 (CV1 벽 하나 빼기, CV2 벽과 밤 함께 빼기)."""
from an_win import *
w=slice(0,14); II=np.vstack([I,744+J]); N=57; BL=np.array_split(np.arange(N),6); WF=[sorted(TRAIN)[k::5] for k in range(5)]; ME=('보정 없음','외기 이력','일사 넣은 이력')
def task(a):
    n,m,cv=a; f_=O+f'mcv_{n}_{ME.index(m)}_{cv}.pkl'
    if os.path.exists(f_): return
    Z={s:X(E9[s],RT[s],II,w,m) for s in TRAIN}; rows=[]
    for W,B in ([([s],np.arange(N)) for s in TRAIN] if cv==1 else [(W,B) for W in WF for B in BL]):
        tr=[s for s in TRAIN if s not in W]; k=np.arange(N) if cv==1 else np.setdiff1d(np.arange(N),B)
        f=MODELS[n]().fit(np.vstack([Z[s][k] for s in tr]),np.concatenate([np.full(len(k),PSI[s]) for s in tr]))
        for s in W: rows+=[(m,n,f'CV{cv}','1월' if t<30 else '2월',int(t),s,PSI[s],p) for t,p in zip(B,f.predict(Z[s][B]))]
    pd.DataFrame(rows,columns=['방법','모델','검증','달','밤','벽','정답','예측']).to_pickle(f_)
if __name__=='__main__':
    T_=[(n,m,cv) for n in ('RF','ANN','SVR','KNN3','2차다항') for cv in (1,2) for m in ME]
    with mp.Pool(4) as p: p.map(task,T_,chunksize=1)
    D=pd.concat([pd.read_pickle(O+f'mcv_{n}_{ME.index(m)}_{cv}.pkl') for n,m,cv in T_]); assert D.groupby(['방법','모델','검증']).size().eq(30*57).all()
    f=lambda g:pd.Series(met(g['정답'],g['예측'])); al=D.assign(달='두 달'); M=pd.concat([D,al]).groupby(['검증','방법','달','모델'],sort=False).apply(f,include_groups=False)
    print(M.groupby(level=[0,1,2],sort=False)[['R2','RMSE','평균차이']].mean().round(3).to_string()); print(M['R2'].unstack().round(3).to_string()); print(M['RMSE'].unstack().round(3).to_string()); M.to_pickle(O+'an_multi_cv.pkl')
