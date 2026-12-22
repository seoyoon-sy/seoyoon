"""현장조건_어긋남_PREREG.txt [추가 3] + 햇빛과 기온의 관계."""
from an_field import *
TS=list(range(4,121,2)); N3=II[:30]; d3=dT[:30]; ET={t:emaf(T0,t)[N3] for t in TS}
def pk(q): cv_=[(lambda r:r.std()/r.mean())((q*d3/(20-ET[t])).mean(1)/d3.mean(1)) for t in TS]; i=int(np.argmin(cv_)); return TS[i],cv_[i],cv_[TS.index(22)]
q0={s:field(s,0,1)[:30] for s in TRAIN}
def job(a):
    n,t=a; av=lambda s:np.c_[d3.mean(1),(q0[s]*d3/(20-ET[t])).mean(1)]; r=[]
    for s in TRAIN: tr=[x for x in TRAIN if x!=s]; g=MODELS[n]().fit(np.vstack([av(x) for x in tr]),np.concatenate([np.full(30,PSI[x]) for x in tr])); r+=[(t,n,PSI[s],v) for v in g.predict(av(s))]
    return pd.DataFrame(r,columns=['τ','모델','정답','예측'])
if __name__=='__main__':
    A={s:pk((VD['normal'][s]['Tp']-VD['normal'][s]['T'][:,RT[s]])[N3]) for s in TRAIN}; B_={s:pk(q0[s]) for s in TRAIN}; C_={s:pk((NS[s]['Tp']-NS[s]['T'][:,RT[s]])[N3]) for s in NS}
    for l,x in (('1월 VOLTRA(일사 있음)',A),('가상 현장 일사 없음',B_)): v=np.array(list(x.values())); print(l,'τ 중앙값',np.median(v[:,0]),'사분위',np.percentile(v[:,0],[25,75]),'최소 최대',v[:,0].min(),v[:,0].max(),'변동계수 % 최적',(100*np.median(v[:,1])).round(2),'22 h',(100*np.median(v[:,2])).round(2))
    print('모사기 일사 0 4벽 τ',{s:(C_[s][0],B_[s][0]) for s in C_})
    tn=int(np.median([v[0] for v in B_.values()]))
    with mp.Pool(4) as p: D=pd.concat(p.map(job,[(n,t) for n in ('ANN','RF','SVR','KNN3','2차다항') for t in dict.fromkeys((22,tn+tn%2))],chunksize=1))
    M=D.groupby(['τ','모델'],sort=False).apply(lambda g:pd.Series(met(g['정답'],g['예측'])),include_groups=False); print(M[['R2','RMSE']].unstack('모델').round(3).to_string())
    G0=pd.read_pickle(O+'sun_in.pkl')['전일사']
    for l,a,b2 in (('1월',0,31),('2월',31,59)):
        g=G0.reshape(-1,24)[a:b2].sum(1)/1000; t=T0.reshape(-1,24)[a:b2]; sx=(0.9*SUN).reshape(-1,24)[a:b2]; hi=g>=np.percentile(g,66.7); lo=g<=np.percentile(g,33.3); rise=t[:,8:18].max(1)-t[:,:9].min(1)
        print(l,'상관 일사-하루평균기온',np.corrcoef(g,t.mean(1))[0,1].round(2),'일사-낮 기온상승',np.corrcoef(g,rise)[0,1].round(2)); 
        for q,k in (('맑은 날',hi),('흐린 날',lo)): print('  ',q,int(k.sum()),'일사',g[k].mean().round(2),'하루 평균기온',t[k].mean().round(1),'낮 기온상승',rise[k].mean().round(1),'| 벽이 햇빛으로 더 받는 몫: 하루 평균',sx[k].mean().round(1),'9~11시',sx[k][:,9:12].mean().round(1))
    with pd.ExcelWriter('/home/user/seoyoon/시정수_보정_정리/결과_외기조건/현장조건_어긋남_결과.xlsx',engine='openpyxl',mode='a',if_sheet_exists='replace') as e: pd.DataFrame([(s,PSI[s],A[s][0],B_[s][0]) for s in TRAIN],columns=['벽','Ψ','τ 1월 VOLTRA','τ 일사 없음']).to_excel(e,sheet_name='추가3_시정수',index=False); M.round(4).reset_index().to_excel(e,sheet_name='추가3_성능',index=False)
