"""다시 받은 5개 파일 점검과 β."""
from vall import *
DN='/tmp/claude-0/s/676462878000/scratchpad/beta_new/'; F=pd.read_pickle(O+'vall.pkl')
R=[]
for f in sorted(os.listdir(DN)):
    c,a=vread744(DN+f); T=a[:,7::2]; s,l=wname(f); m=sorted((np.abs(T-E[x]['T']).max(),x) for x in TRAIN); nh=sorted((np.abs(T[1:]-VD[k][x]['T'][1:]).max(),k,x) for k in ('nh','normal') for x in TRAIN)[0]
    e=E[s]; r=RT[s]; v=dict(Tin=e['Tin'],Tout=e['Tout'],Tp=P2[l],T=T); tv,bv,rv=fitb(v,r); te,be,_=fitb(e,r)
    print(f[17:-4],'→',s,'| 가장 가까운 계단 벽',m[0][1],round(m[0][0],3),'둘째',round(m[1][0],3),'| 1월 자료와',nh[1],nh[2],round(nh[0],2),'| 239, 240, 743 h',T[239,r],T[240,r],T[743,r],'외부유입',a[:,1].max(),'| β',round(bv,4),'모사기',round(be,4),'차 %',round(100*(bv/be-1),2),'τ',tv,te,'R2',round(rv,3)); R.append((s,m[0][1]==s and m[0][0]<.02,bv,tv))
ok=F[F['가장 가까운 벽 일치']]; B=dict(zip(ok['벽'],ok['β VOL'])); Tt=dict(zip(ok['벽'],ok['τ VOL']))
for s,k,b,t in R:
    if k: B[s]=b; Tt[s]=t
print(len(B),'없는 벽',[s for s in TRAIN if s not in B]); v=np.sort(list(B.values())); print('중앙값(지금)',np.median(v),'τ',np.median(list(Tt.values()))); n=len(v)
if n==29: print('마지막 벽 β가 아주 작을 때, 아주 클 때 중앙값',np.median(np.r_[v,-9]),np.median(np.r_[v,9]),'가운데 값들',v[12:17]); q='단열재 조정 0.06+결로 방지 단열재 0.004'; print('모사기 값을 넣으면',np.median(np.r_[v,fitb(E[q],RT[q])[1]]),'τ',np.median(np.r_[list(Tt.values()),fitb(E[q],RT[q])[0]]), 'τ 정렬',np.sort(list(Tt.values())))
pd.to_pickle((B,Tt),O+'vnew.pkl')
