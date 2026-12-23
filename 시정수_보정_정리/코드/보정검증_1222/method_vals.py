"""전체 방법론 그림 프롬프트용 실제 값(벽 0.01+5, VOLTRA 비난방 1월, 난방을 켠 3번째 밤)."""
import sys; sys.argv=['x']
from common import *
s='단열재 조정 0.01+결로 방지 단열재 5'; b=0.839; c=VD['nh'][s]; Ti,To,Tp,Tj=c['Tin'],c['Tout'],c['Tp'],c['T'][:,RT[s]]; Eo=emaf(To,22); j=I[2]; Ei=emaf(Ti[j],22); q=Tp-Tj
P=lambda x,n=1:[round(float(v),n) for v in x]
print('Ψ',PSI[s],'a',1-np.exp(-1/22),'비중 24, 48',1-np.exp(-24/22),np.exp(-24/22)-np.exp(-48/22),np.exp(-48/22),'깊이 인덱스',RT[s])
k=np.arange(48,109,3); print('h',(k-48).tolist()); [print(n,P(v[k],d)) for n,v,d in (('Ti',Ti,1),('To',To,1),('To_avg',Eo,1),('Tsp',Tp,1),('Tsj',Tj,1),('dTs',q,2))]
print('밤3 시각',(j-48).tolist()); [print(n,P(v,d)) for n,v,d in (('Ti',Ti[j],1),('Ti_avg',Ei,1),('To',To[j],1),('To_avg',Eo[j],1),('dTs',q[j],2))]
d1=Ti[j]-Eo[j]; d2=d1+b*(Ti[j]-Ei); dT=Ti[j]-To[j]; print('평균 dT',dT.mean().round(2),'Ti-To_avg',d1.mean().round(2),'β항',(b*(Ti[j]-Ei)).mean().round(2),'D',d2.mean().round(2),'dTs',q[j].mean().round(3),'외기만',(q[j]*dT/d1).mean().round(3),'+β',(q[j]*dT/d2).mean().round(3))
h=8; print('02시 한 시간',j[h]-48,'Ti',Ti[j[h]],'Ei',Ei[h].round(2),'To',To[j[h]],'Eo',Eo[j[h]].round(2),'dTs',q[j[h]].round(3),'dT',dT[h].round(2),'D',d2[h].round(2),'corr',(q[j[h]]*dT[h]/d2[h]).round(3))
X={k:feat(c,RT[s],m,bb) for k,m,bb in (('없음','A',0),('외기','H',0),('외기+β','H',b))}; print('밤별 비율'); [print(k,P(v[:,1]/v[:,0],3),'변동',round(100*(v[:,1]/v[:,0]).std()/(v[:,1]/v[:,0]).mean(),1)) for k,v in X.items()]
for n in MOD:
    M=load(n); print(n,{k:np.round(M[('A' if k=='없음' else 'H',s)].predict(v)[2],3) for k,v in X.items()},'30밤 평균',{k:np.round(M[('A' if k=='없음' else 'H',s)].predict(v).mean(),3) for k,v in X.items()})
S,N,R,W9,_=pd.read_pickle(O+'nine_ts.pkl'); print('9벽 4번째 밤 실제-계산 평균',{w[-6:]:round(float((N[w]['q'][I[3]]-N[w]['com'][3]).mean()),2) for w in W9},'5번째',np.round([float((N[w]['q'][I[4]]-N[w]['com'][4]).mean()) for w in W9],2))
D=pd.read_pickle(O+'ev_five.pkl'); D=D[(D['시험']=='Non-heating')&(D['밤']==4)]; print(D.groupby(['모델','방법'],sort=False).apply(lambda g:pd.Series(met(g['정답'],g['예측'])),include_groups=False).round(3).to_string())
B,T=pd.read_pickle(O+'vnew.pkl'); v=np.array(list(B.values())); print('β 막대 0.25 간격',np.histogram(v,np.arange(0,2.26,.25)),'2.25 이상',np.sort(v[v>=2.25]).round(2)); print('β 정렬',np.sort(v).round(2).tolist())
