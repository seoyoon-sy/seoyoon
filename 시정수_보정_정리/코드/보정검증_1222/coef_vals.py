"""보정계수 그림 값 모음(모두 VOLTRA 결과에서 다시 계산). coef_vals.pkl 저장."""
from vall import *
s='단열재 조정 0.01+결로 방지 단열재 5'; B,T=pd.read_pickle(O+'vnew.pkl'); TS=pd.read_pickle(O+'tau_steps.pkl'); OUTS,OUTN,_,_,_=pd.read_pickle(O+'nine_ts.pkl'); b=float(np.median(list(B.values()))); out={}
# (1) 외기: 두 시각
c=VD['normal'][s]; To=c['Tout']; E22=emaf(To,22); q=c['Tp']-c['T'][:,RT[s]]
out['pair']={h:dict(To=To[h-96:h+1].copy(),Eo=E22[h-96:h+1].copy(),dTs=float(q[h]),Tp=float(c['Tp'][h]),Tt=float(c['T'][h,RT[s]])) for h in (171,522)}
# (2) 실내 계단: 온도와 x, y
f={}
DN='/tmp/claude-0/s/676462878000/scratchpad/beta_new/'
for d in (D,DN):
    for n in os.listdir(d):
        if 'QTest2' in n: f[wname(n)[0]]=(d+n,wname(n)[1])
W={}
for w in TRAIN:
    fn,l=f[w]; a=vread744(fn)[1][:,7::2]; o=OUTS[w]; Ti=E[w]['Tin'][:744]; Ta=emaf(Ti,T[w]); y=(o['q']/o['dT'])/o['r']-1; x=(Ti-Ta)/o['dT']; k=slice(241,441); bb=float((x[k]*y[k]).sum()/(x[k]**2).sum()); assert abs(bb-B[w])<1e-6
    W[w]=dict(x=x,y=y,b=bb,tau=T[w],r=float(o['r']),Tp=P2[l][:744],Tt=a[:,RT[w]],Ti=Ti,Ta=Ta,q=o['q'],r2=float(1-((y[k]-bb*x[k])**2).sum()/((y[k]-y[k].mean())**2).sum()),rmse=float(np.sqrt(((y[k]-bb*x[k])**2).mean())))
out['step']=W; out['s']=s; out['beta']=b
# (3) 난방을 켠 밤: 식의 항
n=VD['nh'][s]; Ti,To2=n['Tin'],n['Tout']; j=np.array(I[2]); Eo=emaf(To2,22)[j]; Ei=emaf(Ti[j],22); d=(n['Tp']-n['T'][:,RT[s]])[j]; dT=Ti[j]-To2[j]; A=Ti[j]-Eo; C=b*(Ti[j]-Ei); cor=d*dT/(A+C)
out['night']=dict(hr=j%24,dTs=d,dT=dT,out=A,ind=C,cor=cor,cor_o=d*dT/A,Ti=Ti[j],To=To2[j],Eo=Eo,Ei=Ei); out['tau']=dict(TS=TS['TS'],C=TS['C'],best=TS['best'],R0=TS['R0'])
X={m:feat(n,RT[s],k,bb) for m,k,bb in (('none','A',0),('out','H',0),('both','H',b))}; out['ratio']={m:v[:,1]/v[:,0] for m,v in X.items()}; pd.to_pickle(out,O+'coef_vals.pkl')
if __name__=='__main__':
    print('β',b,'τ_i 중앙',np.median(list(T.values())),'τ_o 중앙',np.median(list(TS['best'].values())),'예시 벽 R2',round(W[s]['r2'],3),'RMSE',round(W[s]['rmse'],4))
    print('밤 평균',{k:round(float(np.mean(v)),3) for k,v in out['night'].items()},'계단 두 항 합',round(float((A+C).mean()),2),'평균끼리 계산',round(float(d.mean()*dT.mean()/(A+C).mean()),3)); print('Ti 상승',round(float(Ti[j].max()-Ti[j][0]),2))
    print({k:(np.round(v['To'][[0,24,48,72,96]],1).tolist(),round(v['To'][-1],1),round(v['Eo'][-1],2),round(v['dTs'],2)) for k,v in out['pair'].items()})
    for m,v in out['ratio'].items(): print(m,'변동 %',round(100*v.std()/v.mean(),1),'밤3',round(v[2],3),'4~30 평균',round(v[3:].mean(),3))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,3,figsize=(16,5)); k=slice(241,441)
    for w in TRAIN: ax[0].plot(W[w]['x'][k],W[w]['y'][k],lw=.8,color='r' if w==s else 'grey'); ax[1].plot(W[w]['x'][k],W[w]['y'][k],lw=.8,color='r' if w==s else 'grey')
    ax[1].set_ylim(-.05,.8); ax[0].plot([0,.48],[0,.48*b],'g--'); ax[1].plot([0,.48],[0,.48*b],'g--')
    for w in TRAIN: ax[2].plot(W[w]['x'][k],W[w]['y'][k]/B[w],lw=.8,color='r' if w==s else 'grey')
    ax[2].set_title('y/β'); fig.savefig('/tmp/claude-0/s/676462878000/scratchpad/chk_xy.png',dpi=70)
