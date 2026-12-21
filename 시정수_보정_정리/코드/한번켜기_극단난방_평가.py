"""한번켜기_극단난방학습_PREREG.txt 평가. 인자: 모델 이름."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A_=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf
G='/tmp/claude-0/s/676462878000/scratchpad/g/'; O=G+'once/'
win='14h'; I=idx(win); TAU,B,GTH=22,0.852,2.0; NS=16
E3=pd.read_pickle(G+'emu3d_all.pkl'); ON=pd.read_pickle(O+'emu3d_once.pkl'); NEW=pd.read_pickle(G+'step/new30.pkl')
def night_ema(Ti): return np.array([emaf(Ti[h],TAU) for h in I])
def F0(c,r):   # M0: τ22 + 조건부 β
    Ti,To=c['Tin'],c['Tout']; dT=Ti-To; dTs=c['Tp']-c['T'][:,r]
    g=(Ti[I].max(1)-Ti[I][:,0])>=GTH; D=Ti[I]-emaf(To,TAU)[I]+np.where(g[:,None],B*(Ti[I]-night_ema(Ti)),0.0)
    return np.c_[dT[I].mean(1),(dTs[I]*dT[I]/D).mean(1)]
def F1(c,r,k=3):   # M1: 입력 3개 (k=2이면 M1-기본)
    Ti,To=c['Tin'],c['Tout']; dT=Ti-To; dTs=c['Tp']-c['T'][:,r]
    x=np.c_[dT[I].mean(1),(dTs*dT/(Ti-emaf(To,TAU)))[I].mean(1),(Ti[I]-night_ema(Ti)).mean(1)]
    return x[:,:k]
RT={s:rep_of(VD['normal'][s],win) for s in TRAIN}; RX={s:rep_of(VD['test'][s],win) for s in TEST}
RM={s:rep_of(E3[(s,20)],win) for s in TRAIN}
for s in TRAIN:   # 학습 자료에 비난방 VOLTRA가 들어가지 않음을 확인
    assert ON[(s,('once',0))] is not VD['nh'][s] and E3[(s,20)] is not VD['nh'][s]
TRK={'M0':lambda s:[(VD['normal'][s],RT[s])],
     'M1':lambda s:[(E3[(s,20)],RM[s])]+[(ON[(s,('once',i))],RM[s]) for i in range(NS)],
     'M1-기본':lambda s:[(E3[(s,20)],RM[s])]}
FEAT={'M0':F0,'M1':F1,'M1-기본':lambda c,r:F1(c,r,2)}
name=A_[1]; rows=[]
for meth in ['M0','M1','M1-기본']:
    f=FEAT[meth]; FN={s:np.vstack([f(c,r) for c,r in TRK[meth](s)]) for s in TRAIN}; YN={s:np.full(len(FN[s]),PSI[s]) for s in TRAIN}
    for s in TRAIN:
        tr=[x for x in TRAIN if x!=s]; m=MODELS[name]().fit(np.vstack([FN[x] for x in tr]),np.concatenate([YN[x] for x in tr]))
        for se,c in [('VOLTRA 20 ℃ LOCO',VD['normal'][s]),('VOLTRA 비난방',VD['nh'][s]),('3D 모사기 18 ℃',E3[(s,18)]),('3D 모사기 22 ℃',E3[(s,22)]),('새 난방 시작(2D 모사기, 참고)',NEW[(s,'new')])]:
            for n,p in enumerate(m.predict(f(c,RT[s]))): rows.append((name,meth,se,s,n+1,PSI[s],p))
    m=MODELS[name]().fit(np.vstack([FN[x] for x in TRAIN]),np.concatenate([YN[x] for x in TRAIN]))
    for s in TEST:
        for n,p in enumerate(m.predict(f(VD['test'][s],RX[s]))): rows.append((name,meth,'독립 10벽',s,n+1,PSI[s],p))
    print(name,meth,flush=True)
pd.DataFrame(rows,columns=['모델','방법','시험','벽','밤','정답','예측']).to_pickle(O+f'ev_{name}.pkl')
