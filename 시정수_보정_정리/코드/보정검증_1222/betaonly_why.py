"""β만 쓸 때 왜 나빠지는지: 난방 직후 밤(밤 3)의 입력 위치와 벽별 오차 (설명용, 판정과 무관)."""
from common import *
k=2; W=TRAIN; base=VD['normal']
A20=np.array([feat(base[s],RT[s],'A') for s in W]); H20=np.array([feat(base[s],RT[s],'H') for s in W])
f={'보정 없음':lambda c,r:feat(c,r,'A'),'β만':lambda c,r:feat(c,r,'H',Eo=c['Tout'][I]),'외기 이력만':lambda c,r:feat(c,r,'H',0.0),'외기 이력 + β':lambda c,r:feat(c,r,'H')}
dt=A20[0,:,0]; q20=A20[:,:,1]/A20[:,:,0]; h20=H20[:,:,1]/H20[:,:,0]
x={n:np.array([g(VD['nh'][s],RT[s])[k] for s in W]) for n,g in f.items()}; d0=x['보정 없음'][0,0]
print('밤 3 ΔT',d0.round(2)); near=np.argsort(np.abs(dt-d0))[:5]; print('ΔT가 가까운 학습 밤',near+1,dt[near].round(2))
c=base[W[0]]; E=emaf(c['Tout'],TAU); print('그 밤들의 (외기 − 외기 이력 평균)',(c['Tout'][I]-E[I]).mean(1)[near].round(2),'/ 밤 3:',(c['Tout'][I]-E[I]).mean(1)[k].round(2))
for n in f:
    ref=q20 if n in('보정 없음','β만') else h20
    print(n,'비율 / 같은 벽 학습 30밤 평균 비율, 30벽 평균',np.mean((x[n][:,1]/x[n][:,0])/ref.mean(1)).round(3),'| 가까운 5밤 비율 대비',np.mean((x[n][:,1]/x[n][:,0])/ref[:,near].mean(1)).round(3))
o=np.argsort([PSI[s] for s in W]); g3=np.array_split(o,3)
for n in MOD:
    M=load(n); r=[]
    for lab,m in (('보정 없음','A'),('β만','A'),('외기 이력 + β','H')):
        e=np.array([M[(m,s)].predict(x[lab][[i]])[0]-PSI[s] for i,s in enumerate(W)]); r.append(lab+' '+' '.join(f'{e[g].mean():+.3f}' for g in g3))
    print(n,'| Ψ 작은10 중간10 큰10 평균 오차 |',' | '.join(r))
