"""현장조건_어긋남_PREREG.txt [추가 2]."""
from an_field import *
import dataclasses
bn=dataclasses.replace(bj,surf_az_deg=180.0) if dataclasses.is_dataclass(bj) else bj; IN=bn.irradiance()[:744]; NG=np.r_[IN,np.zeros(672)]/(16.032+4.725); NI=II[:30]; dt=dT[:30]; S9N=emaf(sh9(NG),16.5)[NI]; E_=E22(0)[:30]; T_9=T9[:30]
BN={s:cv(NG,Gs[s])[NI] for s in TRAIN}; B0={s:cv(T0,Gs[s])[NI] for s in TRAIN}; q_=lambda s,a:Ks[s]*(20-B0[s]-a*BN[s]); av=lambda q,d:np.c_[dt.mean(1),(q*dt/d).mean(1)]
FD=[('햇빛 없음',0,0)]+[(f'북쪽 벽 흡수율 {a}',a,0) for a in (.9,.6,.3)]+[(f'북쪽 벽 흡수율 {a}, 0.6으로 보정',a,.6) for a in (.9,.6,.3)]
def job(n):
    r=[]
    for s in TRAIN:
        tr=[x for x in TRAIN if x!=s]; y=np.concatenate([np.full(30,PSI[x]) for x in tr]); ga=MODELS[n]().fit(np.vstack([av(q_(x,0),20-E_) for x in tr]),y); gb=MODELS[n]().fit(np.vstack([Z(x,'K2')[:30] for x in tr]),y)
        for lab,a,c in FD:
            if c==0: r+=[('가 일사 없이 학습',lab,n,s,PSI[s],v) for v in ga.predict(av(q_(s,a),20-E_))]
            r+=[('나 학습에서 햇빛 뺌',lab,n,s,PSI[s],v) for v in gb.predict(av(q_(s,a),20-T_9-c*S9N))]
    return pd.DataFrame(r,columns=['학습','현장','모델','벽','정답','예측'])
if __name__=='__main__':
    print('벽 일사 1월 kWh/m2 하루: 동쪽',(I0[:744].sum()/31e3).round(2),'북쪽',(IN.sum()/31e3).round(2),'비',(IN.sum()/I0[:744].sum()).round(2))
    with mp.Pool(4) as p: D=pd.concat(p.map(job,['ANN','RF','SVR','KNN3','2차다항'],chunksize=1))
    M=D.groupby(['학습','현장','모델'],sort=False).apply(lambda g:pd.Series(met(g['정답'],g['예측'])),include_groups=False)
    for q in ('RMSE','평균차이','R2'): print('==',q); print(M[q].unstack('모델').round(3).to_string())
    print('북쪽 0.9 |평균차이|<=0.02 모델 수',(M['평균차이'].abs()<=.02).xs('북쪽 벽 흡수율 0.9',level='현장').groupby(level=0,sort=False).sum().to_dict())
    with pd.ExcelWriter('/home/user/seoyoon/시정수_보정_정리/결과_외기조건/현장조건_어긋남_결과.xlsx',engine='openpyxl',mode='a',if_sheet_exists='replace') as e: M.round(4).reset_index().to_excel(e,sheet_name='추가2_일사없는학습_북쪽벽',index=False)
