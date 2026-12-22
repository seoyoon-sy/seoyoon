"""외기조건_2월_모사기_PREREG.txt 평가. 저장한 1월 모델로 예측만 한다. 2월 자료는 학습, 스케일러, 대표점, 시정수에 쓰지 않는다."""
from common import *
FB=pd.read_pickle(O+'emu3d_feb.pkl'); J=I[:27]; ND=['보정 없음','외기 이력']
JO=VD['normal'][TRAIN[0]]['Tout']; FO=FB[(TRAIN[0],'rule')]['Tout']; ALL=np.r_[JO,FO]; E=emaf(ALL,TAU)[744:]
assert len(JO)==744 and len(FO)==672 and all(np.abs(v['Tout']-FO).max()==0 and np.ptp(v['Tin'])==0 for v in FB.values())
d2=np.array([FO[n].mean()-ALL[744+n[0]-72:744+n[0]].mean() for n in J]); st=np.abs(d2)<=2
def ff(c,r):
    dT=(c['Tin']-c['Tout'])[J]; q=(c['Tp']-c['T'][:,r])[J]; return dict(zip(ND,(np.c_[dT.mean(1),q.mean(1)],np.c_[dT.mean(1),(q*dT/(c['Tin'][J]-E[J])).mean(1)])))
dt2=(20-FO[J]).mean(1); dt1=(20-JO[I]).mean(1); out=(dt2<dt1.min())|(dt2>dt1.max())
print('1월 ΔT',dt1.min().round(2),dt1.max().round(2),'2월',dt2.min().round(2),dt2.max().round(2),'범위 밖 밤',int(out.sum()),(np.where(out)[0]+1).tolist(),'안정적인 밤',int(st.sum()),(np.where(st)[0]+1).tolist())
rows=[]
for n in MOD:
    M=load(n)
    for lab,S,src,rep in (('학습 30벽 (벽 하나 빼기)',TRAIN,'normal',RT),('독립 9벽',TE9,'test',RX)):
        for s in S:
            k=s if s in TRAIN else None
            for m,t in zip('AH',ND):
                rows+=[('1월 VOLTRA',lab,n,t,s,i+1,PSI[s],p) for i,p in enumerate(M[(m,k)].predict(feat(VD[src][s],rep[s],m)))]
                for h in (('rule','jan') if s in TE9 else ('rule',)): rows+=[('2월 '+('규칙' if h=='rule' else '1월 실내대류'),lab,n,t,s,i+1,PSI[s],p) for i,p in enumerate(M[(m,k)].predict(ff(FB[(s,h)],rep[s])[t]))]
D=pd.DataFrame(rows,columns=['자료','시험','모델','방법','벽','밤','정답','예측'])
def T(g): return g.groupby(['시험','방법','모델'],sort=False).apply(lambda x:pd.Series(met(x['정답'],x['예측'])),include_groups=False)
A=T(D[D['자료']=='1월 VOLTRA']); F=T(D[D['자료']=='2월 규칙']); H=T(D[D['자료']=='2월 1월 실내대류'])
C=A[['R2','RMSE','평균차이']].add_prefix('1월 ').join(F[['R2','RMSE','평균차이']].add_prefix('2월 ')); C['R2 변화']=C['2월 R2']-C['1월 R2']; C['통과']=(C['R2 변화']>=-0.05)&(C['2월 평균차이'].abs()<=0.02)
print(C.round(3).to_string()); print(C.groupby(level=[0,1],sort=False)[['1월 R2','1월 RMSE','2월 R2','2월 RMSE','2월 평균차이']].mean().round(3).to_string())
ok={t:[n for n in MOD if all(C.loc[(l,t,n),'통과'] for l in C.index.levels[0])] for t in ND}; print('판정 1 두 시험 모두 통과한 모델',ok)
f=D[D['자료']=='2월 규칙']; mk=f['밤'].isin(np.where(st)[0]+1); mo=f['밤'].isin(np.where(out)[0]+1)
P={k:T(f[x]) for k,x in (('안정적인 밤',mk),('변화가 큰 밤',~mk),('1월 ΔT 범위 안',~mo))}
if out.any(): P['1월 ΔT 범위 밖']=T(f[mo])
S=pd.concat(P,names=['밤 구분']); print(S.reset_index()[lambda x:x['모델']=='2차다항'].round(3).to_string()); SA=S.groupby(level=[0,1,2],sort=False)[['R2','RMSE','평균차이']].mean(); print(SA.round(3).to_string())
z=S.loc['안정적인 밤']['R2']; g2={l:z[(l,'보정 없음','2차다항')]-z[(l,'외기 이력','2차다항')] for l in ('학습 30벽 (벽 하나 빼기)','독립 9벽')}; print('판정 2',g2,all(v>=-0.05 for v in g2.values()))
g3={t:H.loc[('독립 9벽',t)]['R2'].mean()-F.loc[('독립 9벽',t)]['R2'].mean() for t in ND}; print('판정 3',g3,all(abs(v)<=0.02 for v in g3.values()))
u=[u for x in H.index for u in [abs(H.loc[x,'R2']-F.loc[x,'R2'])]]; print('실내 대류 차이 모델별 최대',max(u))
pd.to_pickle(dict(D=D,C=C,S=S,SA=SA,H=H,d2=d2,st=st,out=out,dt1=dt1,dt2=dt2,ok=ok,g2=g2,g3=g3),O+'an_feb.pkl')
