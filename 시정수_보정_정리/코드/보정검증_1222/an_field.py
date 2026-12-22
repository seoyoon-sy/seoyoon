"""현장조건_어긋남_PREREG.txt."""
import sys; sys.argv=['x']
from an_asis import *
from an_ostep import OS,resp
SUN=I0/(16.032+4.725); ME=('M0 보정 없음','M1 외기 이력','M2 햇빛 0.9 가정','M3 햇빛 앎'); dT=(20-T0)[II]; ME_E=EE['K2']
Gs={s:resp(OS[s],RT[s]) for s in TRAIN}; Ks={s:(OS[s]['Tp']-OS[s]['T'][:,RT[s]])[600:].mean()/10 for s in TRAIN}
def gd(g,d): e=np.arange(1,745)/d; return np.interp(e,np.r_[0,np.arange(1,len(g)+1)],np.r_[0,g])
def cv(x,g): w_=np.diff(np.r_[0,g]); w_[-1]+=1-g[-1]; K=len(w_); y=np.r_[np.full(K-1,x[0]),x]; return np.convolve(y,w_,'valid')
def field(s,a,d,cache={}):
    k=(s,round(d,3)); 
    if k not in cache: g=gd(Gs[s],d); cache[k]=(cv(T0,g)[II],cv(SUN,g)[II])
    A,B_=cache[k]; return Ks[s]*(20-A-a*B_)
E22=lambda b_: emaf(T0,TAU)[II]+b_; S9=emaf(sh9(SUN),16.5)[II]; T9=emaf(sh9(T0),16.5)[II]
def zf(q,m,a,b_):
    if m[:2]=='M0': r=q
    elif m[:2]=='M1': r=q*dT/(20-E22(b_))
    else: r=q*dT/(20-T9-b_-(0.9 if m[:2]=='M2' else a)*S9)
    return np.c_[dT.mean(1),r.mean(1)]
SC={'F0 시뮬레이션과 같음':(.9,1,0,0),'F1 햇빛 흡수 0.6':(.6,1,0,0),'F2 햇빛 흡수 0.3':(.3,1,0,0),'F3 햇빛 안 닿음':(0,1,0,0),'F4 열용량 0.5배':(.9,.5,0,0),'F4 열용량 0.8배':(.9,.8,0,0),'F4 열용량 1.2배':(.9,1.2,0,0),'F4 열용량 2배':(.9,2,0,0),'F6 외기 이력 +1 ℃':(.9,1,0,1),'F6 외기 이력 -1 ℃':(.9,1,0,-1)}
rg=np.random.RandomState(0); F5={s:rg.normal(0,.1,100) for s in TRAIN}; F7={s:np.c_[rg.uniform(0,.9,100),np.round(rg.uniform(.7,1.3,100),2),rg.normal(0,.1,100),rg.normal(0,1,100)] for s in TRAIN}
def job(n):
    rows=[]; nt=[]
    for s in TRAIN:
        tr=[x for x in TRAIN if x!=s]; g={}
        for m,kk in (('M0','보정 없음'),('M1','외기 이력'),('M2','K2')): g[m]=MODELS[n]().fit(np.vstack([Z(x,kk)[:30] for x in tr]),np.concatenate([np.full(30,PSI[x]) for x in tr]))
        P_=[(k,)+v for k,v in SC.items()]+[('F5 센서 오차 0.1 ℃',.9,1,e,0) for e in F5[s]]+[('F7 모두 섞기',)+tuple(v) for v in F7[s]]
        for m in ME:
            zz=np.vstack([zf(field(s,a,d)+e,m,a,b_) for _,a,d,e,b_ in P_]); p=g['M2' if m[:2]=='M3' else m[:2]].predict(zz).reshape(len(P_),57)
            for i,c in enumerate(P_):
                for mo,sl in (('1월',slice(0,30)),('2월',slice(30,57))): e=p[i,sl]-PSI[s]; rows.append((c[0],m,n,mo,s,len(e),e.sum(),(e**2).sum(),PSI[s]))
            if n=='2차다항' and m[:2] in ('M1','M3'):
                r=(zz[:,1]/zz[:,0]).reshape(len(P_),57)
                for i,c in enumerate(P_):
                    if c[0][:2]=='F7':
                        for t in (3,6,9,12,15,18,21,24,27): x=r[i,t:t+3]; nt.append((m,s,x.std(ddof=1)/x.mean(),abs(p[i,t:t+3].mean()-PSI[s])))
    return pd.DataFrame(rows,columns=['조건','방법','모델','달','벽','n','e','e2','Ψ']),pd.DataFrame(nt,columns=['방법','벽','변동','오차'])
if __name__=='__main__':
    v=[]
    for s in TRAIN:
        q=field(s,.9,1).mean(1); y=np.r_[(VD['normal'][s]['Tp']-VD['normal'][s]['T'][:,RT[s]]),FB[(s,'rule')]['Tp']-FB[(s,'rule')]['T'][:,RT[s]]][II].mean(1); v.append((np.median(np.abs(q/y-1)[3:30]),np.median(np.abs(q/y-1)[30:]),(q/y)[3:30].mean(),(q/y)[30:].mean()))
    v=np.array(v); print('가상 현장 점검: 밤 평균 오차 중앙값 1월, 2월',np.median(v[:,:2],0).round(4),'비의 평균',np.median(v[:,2:],0).round(4),'벽 최대',v[:,:2].max(0).round(3))
    with mp.Pool(4) as p: R=p.map(job,['ANN','RF','SVR','KNN3','2차다항'],chunksize=1)
    D=pd.concat([r[0] for r in R]); NT=pd.concat([r[1] for r in R])
    def f(g): n_=g['n'].sum(); mu=(g['n']*g['Ψ']).sum()/n_; return pd.Series(dict(R2=1-g['e2'].sum()/(g['n']*(g['Ψ']-mu)**2).sum(),RMSE=np.sqrt(g['e2'].sum()/n_),평균차이=g['e'].sum()/n_))
    M=D.groupby(['달','조건','모델','방법'],sort=False).apply(f,include_groups=False); 
    for q in ('RMSE','평균차이','R2'): print('=== 2차다항',q); print(M.xs('2차다항',level='모델')[q].unstack('방법').round(3).to_string())
    print('=== F7, F3 모델별'); print(M[M.index.get_level_values('조건').isin(['F7 모두 섞기','F3 햇빛 안 닿음'])][['R2','RMSE','평균차이']].unstack('방법').round(3).to_string())
    U=M['RMSE'].unstack('방법'); J1=(U['M1 외기 이력']<U['M0 보정 없음']).groupby(level=[0,1],sort=False).sum(); J2=(U['M2 햇빛 0.9 가정']>U['M1 외기 이력']).groupby(level=[0,1],sort=False).sum(); print(pd.DataFrame({'(가) M1<M0 모델 수':J1,'(다) M2>M1 모델 수':J2}).to_string())
    for m,g in NT.groupby('방법'): g=g.assign(구간=pd.cut(g['변동'],[0,.03,.05,.1,9],labels=['3 % 이하','3~5 %','5~10 %','10 % 초과'])); print(m,'상관',g[['변동','오차']].corr(method='spearman').iloc[0,1].round(3)); print(g.groupby('구간',observed=True)['오차'].agg(['size','mean','median',lambda x:(x>.05).mean()]).round(3).to_string())
    pd.to_pickle(dict(M=M,NT=NT,v=v),O+'an_field.pkl')
