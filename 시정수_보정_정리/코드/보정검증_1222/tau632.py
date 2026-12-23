"""그림의 방법(실내 계단에서 63.2 % 도달 시간)과 우리 방법의 시정수 비교, 프롬프트에 넣을 실제 값."""
from vall import *
R=pd.read_pickle(O+'vall.pkl'); R=R[R['가장 가까운 벽 일치']]
def t63(T):   # 239 h 값에서 600~743 h 평균까지 63.2 % 도달 시각(직선 보간), 온도 올린 뒤 h
    a,b=T[239],T[600:744].mean(); z=(T-a)/(b-a); k=[h for h in range(240,744) if z[h]>=.632][0]; return k-1-239+(.632-z[k-1])/(z[k]-z[k-1])
print('일반벽 63.2 %',{l:round(t63(p),1) for l,p in P2.items()})
V={}
for f in sorted(os.listdir(D)):
    if 'QTest2' in f:
        s,l=wname(f)
        if s in set(R['벽']): V[s]=(t63(vread744(D+f)[1][:,7::2][:,RT[s]]),P2[l],vread744(D+f)[1][:,7::2][:,RT[s]])
v=np.array([x[0] for x in V.values()]); print('열교부 63.2 % 24벽: 중앙',np.median(v).round(1),'최소 최대',v.min().round(1),v.max().round(1))
s='단열재 조정 0.01+결로 방지 단열재 5'; print(s,'열교부 63.2 %',round(V[s][0],1))
# 우리 방법: 외기 이력 시정수
c=VD['normal'][s]; To=c['Tout']; dT=(20-To)[I]; q=(c['Tp']-c['T'][:,RT[s]])[I]; TS=list(range(4,121,2))
r=lambda t:((q*dT/(20-emaf(To,t)[I])).mean(1)/dT.mean(1)); cv=lambda x:100*x.std()/x.mean(); C={t:cv(r(t)) for t in TS}; raw=q.mean(1)/dT.mean(1)
print('변동계수 보정 없음',round(cv(raw),2),'최소',min(C,key=C.get),{t:round(C[t],2) for t in (4,8,12,16,20,22,24,28,36,48,72,96,120)})
A=[min(TS,key=lambda t:cv((lambda qq:(qq*dT/(20-emaf(To,t)[I])).mean(1)/dT.mean(1))((VD['normal'][x]['Tp']-VD['normal'][x]['T'][:,RT[x]])[I]))) for x in TRAIN]; print('30벽 시정수 중앙',np.median(A),'사분위',np.percentile(A,[25,75]),'범위',min(A),max(A),'22 개수',A.count(22)); print('값별 개수',{t:A.count(t) for t in sorted(set(A))})
print('밤별 비율 보정 없음',raw.round(3).tolist()); print('밤별 비율 22 h',r(22).round(3).tolist())
E22=emaf(To,22); print('외기 6시간마다, 12~17일',[(int(h),round(float(To[h]),1),round(float(E22[h]),1)) for h in range(264,409,6)])
# 실내 계단
Tp,T=V[s][1],V[s][2]; d=Tp-T; ss=(d[600:744]/20).mean(); y=d/20/ss-1; av=10+(20-10)*0; J=emaf(np.r_[np.full(240,10.),np.full(504,20.)],22); x=(np.r_[np.full(240,10.),np.full(504,20.)]-J)/20
H=[240,241,242,244,246,249,252,257,263,269,275,281,287,299,311,335]; print('h후, Tp, Tj, dTs, y, b*x'); print([(h-239,round(Tp[h],2),round(T[h],2),round(d[h],2),round(y[h],3),round(.8274*x[h],3)) for h in H]); print('239',Tp[239],T[239],round(d[239],2),'정상',round(ss*20,2))
B=[(x_,round(fitb(dict(Tin=np.r_[np.full(240,10.),np.full(504,20.)],Tout=np.zeros(744),Tp=V[k][1],T=V[k][2][:,None]),0)[1],3)) for x_,k in ((s,s),)]; print(B)
