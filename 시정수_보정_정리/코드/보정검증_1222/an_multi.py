"""여러달_학습_PREREG.txt. 3D 모사기(바로잡은 일사) 1월+2월."""
from an_win import *
w=slice(0,14); II=np.vstack([I,744+J]); N=len(II); BL=np.array_split(np.arange(N),6); JB=np.array_split(np.arange(30),3); d=(20-To[II]).mean(1)
def one3(n):
    rows=[]
    for m in ('보정 없음','외기 이력','일사 넣은 이력'):
        Z={s:X(E9[s],(RT[s] if s in TRAIN else RX[s]),II,w,m) for s in TRAIN+TE9}
        def go(tr,te,lab):
            f=MODELS[n]().fit(np.vstack([Z[s][tr] for s in TRAIN]),np.concatenate([np.full(len(tr),PSI[s]) for s in TRAIN]))
            for s in TE9: rows.extend((m,n,lab,'1월' if t<30 else '2월',int(t),float(d[t]),s,PSI[s],p) for t,p in zip(te,f.predict(Z[s][te])))
        go(np.arange(30),np.arange(30,N),'가 1월만 학습'); go(np.arange(N),np.arange(N),'나 1+2월, 본 밤')
        for b in BL: go(np.setdiff1d(np.arange(N),b),b,'다 1+2월, 새 밤')
        for b in JB: go(np.setdiff1d(np.arange(30),b),b,'비교 1월만, 새 밤')
    return pd.DataFrame(rows,columns=['방법','모델','학습','달','밤','ΔT','벽','정답','예측'])
if __name__=='__main__':
    with mp.Pool(4) as p: D=pd.concat(p.map(one3,['RF','ANN','SVR','KNN3','2차다항'],chunksize=1))
    f=lambda g:pd.Series(met(g['정답'],g['예측'])); M=D.groupby(['방법','학습','달','모델'],sort=False).apply(f,include_groups=False); print(M.groupby(level=[0,1,2],sort=False)[['R2','RMSE','평균차이']].mean().round(3).to_string()); print(M['R2'].unstack().round(3).to_string()); print(M['RMSE'].unstack().round(3).to_string())
    V=[]
    for m in ('보정 없음','외기 이력','일사 넣은 이력'):
        for n in MOD: a,r=M.loc[(m,'다 1+2월, 새 밤','2월',n)],M.loc[(m,'비교 1월만, 새 밤','1월',n),'R2']; V.append((m,n,r,a['R2'],a['RMSE'],a['평균차이'],bool(a['R2']>=r-0.05 and abs(a['평균차이'])<=0.02)))
    V=pd.DataFrame(V,columns=['방법','모델','비교 1월 새 밤 R2','다 2월 R2','다 2월 RMSE','다 2월 평균차이','통과']); print(V.round(3).to_string())
    g=D[(D['학습']=='다 1+2월, 새 밤')&(D['달']=='2월')]; S=g.assign(온도차=np.where(g['ΔT']<14.6,'14.6 ℃ 미만','14.6 ℃ 이상')).groupby(['방법','온도차','모델'],sort=False).apply(f,include_groups=False); print(S.groupby(level=[0,1],sort=False)[['R2','RMSE','평균차이']].mean().round(3).to_string()); pd.to_pickle(dict(M=M,V=V,S=S),O+'an_multi.pkl')
