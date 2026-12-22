"""바깥계단_지연_PREREG.txt 2~5."""
from an_win import *
OS=pd.read_pickle(O+'emu3d_ostep.pkl') if os.path.exists(O+'emu3d_ostep.pkl') else {}; k_=np.arange(201); GRID=[(dd,t) for dd in range(25) for t in range(1,121)]
CUR=np.array([np.where(k_+1>dd,1-np.exp(-np.maximum(k_+1-dd,0)/t),0) for dd,t in GRID])
def resp(c,r): q=c['Tp']-c['T'][:,r]; q0,q1=q[239],q[600:].mean(); return (q0-q[240:])/(q0-q1)
def fitg(g): e=((CUR-g[:201])**2).sum(1); i=e.argmin(); z=[j for j,(dd,t) in enumerate(GRID) if dd==0]; j=z[e[z].argmin()]; return GRID[i]+(np.sqrt(e[i]/201),GRID[j][1],np.sqrt(e[j]/201))
SA=To+0.9*IR/np.asarray(b.h_out)[:1416]; II=np.vstack([I,744+J]); w=slice(0,14)
def sh(x,dd): return x[np.maximum(np.arange(len(x))-dd,0)]
def conv(x,g): ww=np.diff(np.r_[0,g]); ww[-1]+=1-g[-1]; K=len(ww); y=np.r_[np.full(K-1,x[0]),x]; return np.convolve(y,ww,'valid')
def F(c,r,E): h=II; dT=(c['Tin']-c['Tout'])[h]; q=(c['Tp']-c['T'][:,r])[h]; return np.c_[dT.mean(1),(q*dT/(c['Tin'][h]-E[h])).mean(1)]
def one4(a):
    n,E=a; rows=[]
    for p,e in E.items():
        Z={s:F(E9[s],RT[s] if s in TRAIN else RX[s],e) for s in TRAIN+TE9}; fit=lambda tr:MODELS[n]().fit(np.vstack([Z[x][:30] for x in tr]),np.concatenate([np.full(30,PSI[x]) for x in tr]))
        for lab,f,S in [('독립 9벽',fit(TRAIN),TE9)]+([('학습 30벽 (벽 하나 빼기)',fit([x for x in TRAIN if x!=s]),[s]) for s in TRAIN] if n=='2차다항' else []):
            for s in S: rows+=[(p,lab,n,'1월' if i<30 else '2월',i,s,PSI[s],v) for i,v in enumerate(f.predict(Z[s]))]
    return pd.DataFrame(rows,columns=['이력','시험','모델','달','밤','벽','정답','예측'])
if __name__=='__main__':
    R_=pd.DataFrame([(s,PSI[s],int(RT[s]))+fitg(resp(OS[s],RT[s])) for s in TRAIN],columns=['벽','Ψ','대표점','지연 d (h)','τ (h)','오차','τ (지연 없음)','오차 (지연 없음)']).sort_values('Ψ'); print(R_.round(3).to_string()); dm,tm=int(np.median(R_['지연 d (h)'])),int(np.median(R_['τ (h)'])); G_=np.median([resp(OS[s],RT[s]) for s in TRAIN],0); t0=R_['τ (지연 없음)'].median(); print('대표 지연',np.median(R_['지연 d (h)']),'τ',np.median(R_['τ (h)']),'사분위',R_[['지연 d (h)','τ (h)','τ (지연 없음)']].quantile([.25,.75]).values.tolist(),'지연 없음 τ',t0)
    print('대표 반응 곡선 g(k)',{k:round(float(G_[k]),3) for k in (0,2,4,6,8,10,12,14,16,20,24,30,36,48,72,96)})
    E={'P0 기온, τ 22 h':emaf(To,TAU),f'P1 기온, 지연 {dm} h + τ {tm} h':emaf(sh(To,dm),tm),f'P2 기온+일사, 지연 {dm} h + τ {tm} h':emaf(sh(SA,dm),tm),'P3 기온+일사, 반응 곡선 그대로':conv(SA,G_)}
    with mp.Pool(4) as p: D=pd.concat(p.map(one4,[(n,E) for n in ('RF','ANN','SVR','KNN3','2차다항')],chunksize=1))
    f=lambda g:pd.Series(met(g['정답'],g['예측'])); M=D.groupby(['시험','이력','모델','달'],sort=False).apply(f,include_groups=False).unstack('달'); T=pd.DataFrame({'1월 R2':M[('R2','1월')],'1월 RMSE':M[('RMSE','1월')],'2월 R2':M[('R2','2월')],'2월 RMSE':M[('RMSE','2월')],'2월 평균차이':M[('평균차이','2월')]}); T['통과']=(T['2월 R2']>=T['1월 R2']-0.05)&(T['2월 평균차이'].abs()<=0.02); print(T.round(3).to_string()); print(T.xs('독립 9벽').groupby(level=0,sort=False)[['1월 R2','1월 RMSE','2월 R2','2월 RMSE','2월 평균차이']].mean().round(3).to_string())
    dn=(20-To[II]).mean(1); oo=np.r_[np.zeros(30,bool),(dn[30:]<dn[:30].min())|(dn[30:]>dn[:30].max())]; g=D[(D['달']=='2월')&(D['시험']=='독립 9벽')]; Q=g.assign(온도차=np.where(oo[g['밤']],'범위 밖 7밤','범위 안 20밤')).groupby(['이력','온도차','모델'],sort=False).apply(f,include_groups=False); print(Q.groupby(level=[0,1],sort=False)[['R2','RMSE','평균차이']].mean().round(3).to_string()); print(Q.xs('2차다항',level=2).round(3).to_string())
    C=[]
    for p,e in E.items():
        for s in TRAIN+TE9: z=F(E9[s],RT[s] if s in TRAIN else RX[s],e); r=z[:,1]/z[:,0]; C.append((p,s,r[30:].mean()/r[3:30].mean(),100*r[3:30].std()/r[3:30].mean(),100*r[30:].std()/r[30:].mean()))
    C=pd.DataFrame(C,columns=['이력','벽','2월/1월 비율','1월 밤 변동 %','2월 밤 변동 %']); print(C.groupby('이력',sort=False).median(numeric_only=True).round(3).to_string()); pd.to_pickle(dict(R=R_,G=G_,T=T,Q=Q,C=C,dm=dm,tm=tm),O+'an_ostep.pkl')
