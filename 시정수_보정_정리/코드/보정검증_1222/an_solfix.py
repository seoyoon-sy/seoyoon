"""바깥계단_지연_PREREG.txt [추가]: 일사 항에 바깥 복사(4.725)를 넣은 결과. python an_solfix.py main|multi"""
import sys; WHAT=sys.argv[1]; sys.argv=['x']
from an_ostep import *
z=pd.read_pickle(O+'an_ostep.pkl'); G_=z['G']; dm=float(np.median(z['R']['지연 d (h)'])); tm=float(np.median(z['R']['τ (h)'])); assert (dm,tm)==(9.0,16.5); dm=9; ho=np.asarray(b.h_out)[:1416]
SF=To+0.9*IR/(16.032+4.725); SH=To+0.9*IR/(ho+4.725)
E={'P0 기온, τ 22 h':emaf(To,TAU),'P1 기온, 지연 9 h + τ 16.5 h':emaf(sh(To,dm),tm),'S1 기온+일사, τ 22 h':emaf(SF,TAU),'S2 기온+일사, 지연 9 h + τ 16.5 h':emaf(sh(SF,dm),tm),'S3 기온+일사, 대표 반응 곡선':conv(SF,G_),'S2h 시간별 대류계수 비교':emaf(sh(SH,dm),tm)}
f=lambda g:pd.Series(met(g['정답'],g['예측'])); dn=(20-To[II]).mean(1); BL=np.array_split(np.arange(57),6)
def mult(n):
    rows=[]
    for p in list(E)[:4]:
        Z={s:F(E9[s],RT[s] if s in TRAIN else RX[s],E[p]) for s in TRAIN+TE9}
        for B in BL:
            k=np.setdiff1d(np.arange(57),B); m=MODELS[n]().fit(np.vstack([Z[s][k] for s in TRAIN]),np.concatenate([np.full(len(k),PSI[s]) for s in TRAIN])); rows+=[(p,n,'1월' if t<30 else '2월',int(t),s,PSI[s],v) for s in TE9 for t,v in zip(B,m.predict(Z[s][B]))]
    return pd.DataFrame(rows,columns=['이력','모델','달','밤','벽','정답','예측'])
if __name__=='__main__':
    NM=('RF','ANN','SVR','KNN3','2차다항')
    if WHAT=='main':
        with mp.Pool(2) as p: D=pd.concat(p.map(one4,[(n,E) for n in NM],chunksize=1))
        M=D.groupby(['시험','이력','모델','달'],sort=False).apply(f,include_groups=False).unstack('달'); T=pd.DataFrame({'1월 R2':M[('R2','1월')],'1월 RMSE':M[('RMSE','1월')],'2월 R2':M[('R2','2월')],'2월 RMSE':M[('RMSE','2월')],'2월 평균차이':M[('평균차이','2월')]}); T['통과']=(T['2월 R2']>=T['1월 R2']-0.05)&(T['2월 평균차이'].abs()<=0.02); print(T.round(3).to_string()); print(T.xs('독립 9벽').groupby(level=0,sort=False).mean().round(3).to_string())
        oo=np.r_[np.zeros(30,bool),(dn[30:]<dn[:30].min())|(dn[30:]>dn[:30].max())]; g=D[(D['달']=='2월')&(D['시험']=='독립 9벽')]; Q=g.assign(온도차=np.where(oo[g['밤']],'범위 밖 7밤','범위 안 20밤')).groupby(['이력','온도차','모델'],sort=False).apply(f,include_groups=False); print(Q.groupby(level=[0,1],sort=False)[['R2','RMSE','평균차이']].mean().round(3).to_string())
        C=[]
        for p,e in E.items():
            for s in TRAIN+TE9: y=F(E9[s],RT[s] if s in TRAIN else RX[s],e); r=y[:,1]/y[:,0]; C.append((p,s,r[30:].mean()/r[3:30].mean(),100*r[3:30].std()/r[3:30].mean(),100*r[30:].std()/r[30:].mean()))
        C=pd.DataFrame(C,columns=['이력','벽','2월/1월 비율','1월 밤 변동 %','2월 밤 변동 %']); print(C.groupby('이력',sort=False).median(numeric_only=True).round(3).to_string()); print('분모 최소 2월',{p:(20-e)[II[30:]].min().round(1) for p,e in E.items()}); pd.to_pickle(dict(T=T,Q=Q,C=C,D=D),O+'an_solfix_main.pkl')
    else:
        with mp.Pool(2) as p: D=pd.concat(p.map(mult,NM,chunksize=1))
        M=D.groupby(['이력','모델','달'],sort=False).apply(f,include_groups=False); print(M.groupby(level=[0,2],sort=False)[['R2','RMSE','평균차이']].mean().round(3).to_string()); print(M[['R2','RMSE','평균차이']].unstack('달').round(3).to_string()); pd.to_pickle(dict(M=M,D=D),O+'an_solfix_multi.pkl')
