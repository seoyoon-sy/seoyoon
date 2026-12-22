"""1월 VOLTRA 학습 30벽: 벽 하나 빼기에서 KNN 이웃 3개가 시험한 밤과 같은 밤인가, 같은 온도차인데 표면온도차가 다른 밤이 있는가."""
from common import *
from sklearn.pipeline import Pipeline
for m,lab in (('A','보정 없음'),('H','외기 이력')):
    Z={s:feat(VD['normal'][s],RT[s],m) for s in TRAIN}; same=[]
    for s in TRAIN:
        tr=[x for x in TRAIN if x!=s]; A=np.vstack([Z[x] for x in tr]); y=np.concatenate([np.full(30,PSI[x]) for x in tr]); nt=np.tile(np.arange(30),29); g=MODELS['KNN3']().fit(A,y)
        if isinstance(g,Pipeline): q=g[:-1].transform(Z[s]); k=g[-1]
        else: q=Z[s]; k=g
        ix=k.kneighbors(q,return_distance=False); same+=list((nt[ix]==np.arange(30)[:,None]).mean(1))
    same=np.array(same); print(lab,'이웃 중 같은 밤 비율',same.mean().round(3),'3개 모두 같은 밤',(same==1).mean().round(3),'하나 이상',(same>0).mean().round(3))
    w='결로 방지 단열재 1.6'; z=Z[w]; P=[(abs(z[i,0]-z[j,0]),abs(z[i,1]-z[j,1]),i+1,j+1,z[i],z[j]) for i in range(1,30) for j in range(i+1,30)]; near=[p for p in P if p[0]<=0.5]; b=max(near,key=lambda p:p[1]); print('  온도차 0.5 ℃ 이내 밤 쌍',len(near),'표면온도차 차이 중앙값',np.median([p[1] for p in near]).round(3),'최대',b[1].round(3),'밤',b[2],b[3],b[4].round(2),b[5].round(2))
    i,j=b[2]-1,b[3]-1; print('  같은 두 밤의 다른 벽',[(s,round(float(PSI[s]),3),Z[s][[i,j]].round(2).tolist()) for s in ('결로 방지 단열재 1.6','단열재 조정 0.01+결로 방지 단열재 5','단열재 조정 0.01+결로 방지 단열재 8.2')]); dn=[z_[0] for z_ in Z[w]]; print('  밤마다 온도차가 다른가',len(set(np.round(dn,3))))
print(type(MODELS['KNN3']()))
