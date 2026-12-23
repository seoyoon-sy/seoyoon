"""실내 시정수가 긴 9벽: 공통값과 자기 값으로 계산한 ΔTs 시계열(대표값하나_영향_PREREG.txt 추가)."""
from vall import *
DN='/tmp/claude-0/s/676462878000/scratchpad/beta_new/'; B,T=pd.read_pickle(O+'vnew.pkl'); BC=0.8390174700163557; W9=[s for s in sorted(TRAIN,key=lambda s:PSI[s]) if T[s]>=33]; W21=[s for s in TRAIN if T[s]<33]
FN={}
for d in (D,DN):
    for f in os.listdir(d):
        if 'QTest2' in f: FN[wname(f)[0]]=(d+f,wname(f)[1])
OUTS={}; OUTN={}
for s in TRAIN:
    f,l=FN[s]; a=vread744(f)[1][:,7::2]; assert np.abs(a-E[s]['T']).max()<.02; Ti=E[s]['Tin'][:744]; To=E[s]['Tout'][:744]; q=P2[l][:744]-a[:,RT[s]]; dT=Ti-To; r=(q/dT)[600:744].mean()
    m=lambda b,t:r*(dT+b*(Ti-emaf(Ti,t))); OUTS[s]=dict(q=q,dT=dT,r=r,none=m(0,22),com=m(BC,22),own=m(B[s],T[s]))
    c=VD['nh'][s]; Ti=c['Tin']; To=c['Tout']; q=c['Tp']-c['T'][:,RT[s]]; dT=Ti-To; Eo=emaf(To,22); d=(Ti-Eo)[I]
    r=((q[I]*dT[I]/d).mean(1)/dT[I].mean(1))[3:].mean(); g=(Ti[I].max(1)-Ti[I][:,0])>=GTH; assert list(np.where(g)[0])==[2]
    m=lambda b,t:r*(d+np.where(g[:,None],b*(Ti[I]-nema(Ti,t)),0)); OUTN[s]=dict(q=q,dT=dT,Ti=Ti,To=To,r=r,none=m(0,22),com=m(BC,22),own=m(B[s],T[s]))
R=[]
for s in TRAIN:
    o=OUTS[s]; w=slice(241,441); n=OUTN[s]; q3=n['q'][I[2]]; x=dict(벽=s,Ψ=PSI[s],무리='33 h 이상' if s in W9 else '22~23 h',β=B[s],τ=T[s],계단_ΔTs정상=o['q'][600:744].mean(),계단_ΔTs최대=o['q'][241:441].max())
    for k,nm in (('none','β 없음'),('com','공통값'),('own','자기 값')):
        e=o[k][w]-o['q'][w]; x['계단 RMSE '+nm]=np.sqrt((e**2).mean()); x['계단 평균차 '+nm]=e.mean(); e=n[k][2]-q3; x['밤3 RMSE '+nm]=np.sqrt((e**2).mean()); x['밤3 평균차 '+nm]=e.mean()
    x['밤3 ΔTs 평균']=q3.mean(); R.append(x)
R=pd.DataFrame(R); pd.to_pickle((OUTS,OUTN,R,W9,np.array(I)),O+'nine_ts.pkl')
if __name__=='__main__':
    pd.set_option('display.width',250); x=R[R['무리']=='33 h 이상'].sort_values('Ψ').copy(); x['벽']=[v[-22:] for v in x['벽']]
    print(x[['벽','Ψ','β','τ','계단_ΔTs정상','계단_ΔTs최대']+[c for c in x if c.startswith('계단 ')]].round(3).to_string()); print(x[['벽','밤3 ΔTs 평균']+[c for c in x if c.startswith('밤3 RMSE') or c.startswith('밤3 평균차')]].round(3).to_string())
    c=[c for c in R if 'RMSE' in c or '평균차' in c or '정상' in c or 'ΔTs 평균' in c]; print(R.groupby('무리')[c].mean().T.round(3))
    n=OUTN[W9[0]]; print('밤3 Ti',n['Ti'][I[2]].round(1),'ΔT 평균 밤2,3,4',[n['dT'][I[k]].mean().round(1) for k in (1,2,3)])
