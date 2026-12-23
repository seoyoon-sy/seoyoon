"""9벽이 공통값으로도 Ψ가 맞는 이유(대표값하나_영향_PREREG.txt 추가 2)."""
import sys; sys.argv=['x']
from common import *
B,T=pd.read_pickle(O+'vnew.pkl'); BC=0.8390174700163557; W9=[s for s in sorted(TRAIN,key=lambda s:PSI[s]) if T[s]>=33]; BL=np.array_split(np.arange(30),6)
def job(a):
    n,s=a; Z={x:feat(VD['normal'][x],RT[x],'H',0,22) for x in TRAIN if x!=s}; X=feat(VD['nh'][s],RT[s],'H',BC,22); full=load(n)[('H',s)].predict(X); r=[]
    for b in BL:
        k=np.setdiff1d(np.arange(30),np.arange(b[0]-2,b[-1]+3)); assert not set(k)&set(b)
        g=MODELS[n]().fit(np.vstack([Z[x][k] for x in Z]),np.concatenate([np.full(len(k),PSI[x]) for x in Z])); r+=[(n,s,t+1,PSI[s],full[t],v) for t,v in zip(b,g.predict(X[b]))]
    return pd.DataFrame(r,columns=['모델','벽','밤','정답','같은 밤 있음','같은 밤 뺌'])
if __name__=='__main__':
    import multiprocessing as mp
    with mp.Pool(4) as p: D=pd.concat(p.map(job,[(n,s) for n in ('ANN','RF','SVR','KNN3','2차다항') for s in W9],chunksize=1))
    D.to_pickle(O+'an_why9.pkl')
    for lab,d in (('30밤',D),('난방을 켠 밤',D[D['밤']==3])):
        print(lab)
        for n,g in d.groupby('모델',sort=False): print(' ',n,{k:{q:round(v,3) for q,v in met(g['정답'],g[k]).items()} for k in ('같은 밤 있음','같은 밤 뺌')})
    S,N,R,_,_=pd.read_pickle(O+'nine_ts.pkl'); q=np.array([S[s]['q'][600:744].mean() for s in TRAIN]); y=np.array([PSI[s] for s in TRAIN]); o=np.argsort(y); m9=np.array([s in W9 for s in TRAIN])
    print('ΔTs정상, Ψ, 9벽',[(round(q[i],2),round(y[i],3),bool(m9[i])) for i in o])
    f=lambda m:np.polyfit(q[m],y[m],1)[0]*.1; print('0.1 ℃당 Ψ: 9벽',round(f(m9),4),'나머지',round(f(~m9),4),'나머지 중 Ψ>0.51',round(f(~m9&(y>.51)),4))
    dd=[]
    for s in TRAIN:
        a,b=feat(VD['nh'][s],RT[s],'H',BC,22)[2],feat(VD['nh'][s],RT[s],'H',B[s],T[s])[2]; dd.append((a[1]-b[1],b[1]))
    dd=np.array(dd); print('밤3 보정 ΔTs 공통-자기: 9벽',dd[m9,0].round(3),'평균 절대',np.abs(dd[m9,0]).mean().round(3),'나머지',np.abs(dd[~m9,0]).mean().round(3))
    G=pd.read_pickle(O+'an_group.pkl'); G=G[(G['종류']=='실내')&(G['밤']==3)].pivot_table(index=['무리','모델','벽'],columns='방법',values='예측'); e=(G['공통값']-G['자기 값']).abs(); print('밤3 Ψ 공통-자기 평균 절대, 최대'); print(e.groupby(level=[0,1]).agg(['mean','max']).round(4).to_string())
