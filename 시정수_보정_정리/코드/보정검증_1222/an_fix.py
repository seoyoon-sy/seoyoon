"""2월_일사시각수정_PREREG.txt 평가. 학습은 바로잡은 일사의 모사기 1월 30벽만. 2월은 검증에만."""
import os
from common import *
E9=pd.read_pickle(O+'emu3d_sunfix.pkl'); J=744+I[:27]; ND=['보정 없음','외기 이력']; z=pd.read_pickle(O+'an_feb.pkl')
def ff(c,r,II):
    E=emaf(c['Tout'],TAU)[II]; dT=(c['Tin']-c['Tout'])[II]; q=(c['Tp']-c['T'][:,r])[II]; assert np.ptp(c['Tin'])==0; return np.c_[dT.mean(1),q.mean(1)],np.c_[dT.mean(1),(q*dT/(c['Tin'][II]-E)).mean(1)]
def one(n):
    rows=[]; X={s:ff(E9[s],RT[s],I) for s in TRAIN}
    for k,t in enumerate(ND):
        for s in [None]+TRAIN:
            tr=[x for x in TRAIN if x!=s]; m=MODELS[n]().fit(np.vstack([X[x][k] for x in tr]),np.concatenate([np.full(30,PSI[x]) for x in tr]))
            for w in (TE9 if s is None else [s]):
                r=RT[w] if s else RX[w]
                for d,II in (('1월',I),('2월',J)): rows+=[(d,'독립 9벽' if s is None else '학습 30벽 (벽 하나 빼기)',t,n,w,i+1,PSI[w],p) for i,p in enumerate(m.predict(ff(E9[w],r,II)[k]))]
    pd.DataFrame(rows,columns=['자료','시험','방법','모델','벽','밤','정답','예측']).to_pickle(O+f'fix_{n}.pkl'); print(n,flush=True)
if __name__=='__main__':
    import multiprocessing as mp
    if not all(os.path.exists(O+f'fix_{n}.pkl') for n in MOD):
        with mp.Pool(4) as p: p.map(one,['RF','SVR','ANN','KNN3','2차다항'],chunksize=1)
    D=pd.concat([pd.read_pickle(O+f'fix_{n}.pkl') for n in MOD]); T=lambda g:g.groupby(['시험','방법','모델'],sort=False).apply(lambda x:pd.Series(met(x['정답'],x['예측'])),include_groups=False)
    A,F=T(D[D['자료']=='1월']),T(D[D['자료']=='2월']); C=A[['R2','RMSE','평균차이']].add_prefix('1월 ').join(F[['R2','RMSE','평균차이']].add_prefix('2월 ')); C['통과']=(C['2월 R2']>=C['1월 R2']-0.05)&(C['2월 평균차이'].abs()<=0.02)
    C['1월 R2 (지금 일사, VOLTRA)']=[z['C'].loc[x,'1월 R2'] for x in C.index]; C['2월 R2 (지금 일사)']=[z['C'].loc[x,'2월 R2'] for x in C.index]
    print(C.round(3).to_string()); print(C.drop(columns='통과').groupby(level=[0,1],sort=False).mean().round(3).to_string())
    ok={t:[n for n in MOD if all(C.loc[(l,t,n),'통과'] for l in C.index.levels[0])] for t in ND}; print('판정 1',ok)
    f=D[D['자료']=='2월']; st,out=z['st'],z['out']; Q=[]
    for l,k in (('안정적인 밤',st),('변화가 큰 밤',~st),('1월 ΔT 범위 안',~out),('1월 ΔT 범위 밖',out)): x=T(f[f['밤'].isin(np.where(k)[0]+1)]).reset_index(); x.insert(0,'밤 구분',l); Q.append(x)
    Q=pd.concat(Q); print(Q[Q['모델']=='2차다항'].round(3).to_string()); print(Q.groupby(['밤 구분','시험','방법'],sort=False)[['R2','RMSE','평균차이']].mean().round(3).to_string())
    q=Q[(Q['밤 구분']=='안정적인 밤')&(Q['모델']=='2차다항')].set_index(['시험','방법'])['R2']; g={l:q[(l,'보정 없음')]-q[(l,'외기 이력')] for l in C.index.levels[0]}; print('판정 2',g,all(v>=-0.05 for v in g.values()))
    rr=[]
    for s in TRAIN: a=ff(E9[s],RT[s],I)[1]; b=ff(E9[s],RT[s],J)[1]; a0=feat(VD['normal'][s],RT[s],'H'); rr.append((s,(b[:,1]/b[:,0]).mean()/(a[3:,1]/a[3:,0]).mean(),(a[:,1]/a[:,0]).mean()/(a0[:,1]/a0[:,0]).mean()))
    rr=pd.DataFrame(rr,columns=['벽','2월/1월 비율','1월 비율 바로잡음/지금']); print(rr.describe().round(3).to_string())
    pd.to_pickle(dict(C=C,Q=Q,ok=ok,g=g,rr=rr),O+'an_fix.pkl')
