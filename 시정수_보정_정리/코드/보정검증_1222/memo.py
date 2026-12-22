"""설명용 집계(합격 기준 없음): 보정 없음 모델이 처음 보는 벽을 예측할 때, 학습 자료 중 어느 밤의 자료를 근거로 쓰는가. 학습 VOLTRA 20 ℃ 29벽 x 30밤, 벽 하나 빼기."""
from common import *
WX=pd.read_pickle(G+'emu_wx.pkl'); ngt=np.tile(np.arange(30),29); K,F=load('KNN3'),load('RF')
dT=np.array([VD['normal'][s]['Tin'][I].mean(1)-VD['normal'][s]['Tout'][I].mean(1) for s in TRAIN]); print('같은 밤 ΔT의 벽 사이 최대 차이',np.ptp(dT,axis=0).max(),'℃, 서로 다른 밤 ΔT 간격 중앙값',np.median(np.diff(np.sort(dT[0]))).round(3))
print(type(K[('A',TRAIN[0])]),type(F[('A',TRAIN[0])])); r={}
for m in 'AH':
    X={s:feat(VD['normal'][s],RT[s],m,0.0) for s in TRAIN}
    kn,rf=[],[]
    for s in TRAIN:
        tr=np.vstack([X[w] for w in TRAIN if w!=s]); q=X[s]; k=K[(m,s)]; f=F[(m,s)]
        pre=lambda o,x: o[:-1].transform(x) if hasattr(o,'steps') and len(o.steps)>1 else x
        kk=k[-1] if hasattr(k,'steps') else k; ff=f[-1] if hasattr(f,'steps') else f
        nb=kk.kneighbors(pre(k,q),return_distance=False); kn.append((ngt[nb]==np.arange(30)[:,None]).mean(1))
        Lt,Lq=ff.apply(pre(f,tr)),ff.apply(pre(f,q)); w=np.zeros((30,len(tr)))
        for t in range(Lt.shape[1]): e=Lq[:,t][:,None]==Lt[:,t][None]; w+=e/e.sum(1,keepdims=True)
        w/=Lt.shape[1]; rf.append([w[i,ngt==i].sum() for i in range(30)])
    r[m]=(np.mean(kn),np.mean(rf))
print({('보정 없음' if m=='A' else '외기 이력 보정'):dict(KNN=round(a*100,1),RF=round(b*100,1)) for m,(a,b) in r.items()},'% = 같은 밤 자료가 근거에서 차지하는 비율. 우연이면',round(100/30,1))
