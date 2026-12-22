"""독립벽_난방직후_PREREG 평가. 인자: 모델 이름."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A_=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf
G='/tmp/claude-0/s/676462878000/scratchpad/g/'; O=G+'indnh/'
win='14h'; I=idx(win); TAU,B,GTH=22,0.839,2.0
E3=pd.read_pickle(G+'emu3d_all.pkl'); IND=pd.read_pickle(O+'emu3d_indnh.pkl')
TE=[s for s in TEST if s!='Model A']; assert len(TE)==9 and all((s,'nh') in IND for s in TE)
def night_ema(Ti): return np.array([emaf(Ti[h],TAU) for h in I])
def F(c,r,m):
    Ti,To=c['Tin'],c['Tout']; dT=Ti-To; dTs=c['Tp']-c['T'][:,r]
    if m=='A 보정 없음': return np.c_[dT[I].mean(1),dTs[I].mean(1)]
    g=(Ti[I].max(1)-Ti[I][:,0])>=GTH
    if m=='B 외기 이력만': g=np.zeros_like(g)
    D=Ti[I]-emaf(To,TAU)[I]+np.where(g[:,None],B*(Ti[I]-night_ema(Ti)),0.0)
    return np.c_[dT[I].mean(1),(dTs[I]*dT[I]/D).mean(1)]
RT={s:rep_of(VD['normal'][s],win) for s in TRAIN}; RX={s:rep_of(VD['test'][s],win) for s in TE}
TRD={s:VD['normal'][s] for s in TRAIN}
for s in TRAIN: assert TRD[s] is not VD['nh'][s] and TRD[s] is not E3[(s,'nh')]   # 비난방 자료는 학습에 넣지 않음
name=A_[1]; rows=[]
for m in ['A 보정 없음','B 외기 이력만','C 외기 이력 + β']:
    FN={s:F(TRD[s],RT[s],m) for s in TRAIN}
    for s in TRAIN:
        tr=[x for x in TRAIN if x!=s]
        mod=MODELS[name]().fit(np.vstack([FN[x] for x in tr]),np.concatenate([np.full(len(FN[x]),PSI[x]) for x in tr]))
        for n,p in enumerate(mod.predict(F(E3[(s,'nh')],RT[s],m))): rows.append((name,m,'학습 30벽 (3D 모사기, 교차검증, 참고)',s,n+1,PSI[s],p))
    mod=MODELS[name]().fit(np.vstack([FN[x] for x in TRAIN]),np.concatenate([np.full(len(FN[x]),PSI[x]) for x in TRAIN]))
    for s in TE:
        for n,p in enumerate(mod.predict(F(IND[(s,'nh')],RX[s],m))): rows.append((name,m,'독립 9벽 (3D 모사기)',s,n+1,PSI[s],p))
    print(name,m,flush=True)
pd.DataFrame(rows,columns=['모델','방법','시험','벽','밤','정답','예측']).to_pickle(O+f'ev_{name}.pkl')
