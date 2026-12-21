"""사전등록 실내튐_밤안조건부β_PREREG.txt 평가, 계수만 3D 모사기 10 → 20 ℃ 값(β_3D모사기_재계산_PREREG.txt 4절)으로 바꿈. 탐색 결과."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A_=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf
O='/tmp/claude-0/s/676462878000/scratchpad/g/'
win='14h'; I=idx(win); TO,TI,B,GTH=22,22,0.839,2.0
NEW=pd.read_pickle(O+'step/new30.pkl')
def gate(Ti): return (Ti[I].max(1)-Ti[I][:,0])>=GTH
def F(c,r,meth,cnt=None):
    Ti,To=c['Tin'],c['Tout']; dT=Ti-To; dTs=c['Tp']-c['T'][:,r]
    Db=dT[I] if meth=='G0' else Ti[I]-emaf(To,TO)[I]
    ei=np.array([emaf(Ti[h],TI) for h in I]); g=gate(Ti)
    D=Db+np.where(g[:,None],B*(Ti[I]-ei),0.0)
    if cnt is not None: cnt.append(g)
    return np.c_[dT[I].mean(1),(dTs[I]*dT[I]/D).mean(1)]
RT={s:rep_of(VD['normal'][s],win) for s in TRAIN}; RX={s:rep_of(VD['test'][s],win) for s in TEST}
for s in TRAIN: assert not gate(VD['normal'][s]['Tin']).any()
rows=[]; G=[]
for name in A_[1:]:
    for meth in ['GO']:
        FN={s:F(VD['normal'][s],RT[s],meth) for s in TRAIN}
        for s in TRAIN:
            tr=[x for x in TRAIN if x!=s]; m=MODELS[name]().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
            for se,c in [('LOCO',VD['normal'][s]),('VOLTRA 비난방',VD['nh'][s]),('새 난방 시작(모사기)',NEW[(s,'new')])]:
                cnt=[]; p_=m.predict(F(c,RT[s],meth,cnt))
                for n,p in enumerate(p_): rows.append((name,meth,se,s,n+1,PSI[s],p,bool(cnt[0][n])))
        m=MODELS[name]().fit(np.vstack([FN[x] for x in TRAIN]),np.repeat([PSI[x] for x in TRAIN],30))
        for s in TEST:
            cnt=[]; p_=m.predict(F(VD['test'][s],RX[s],meth,cnt))
            for n,p in enumerate(p_): rows.append((name,meth,'독립 10벽',s,n+1,PSI[s],p,bool(cnt[0][n])))
    print(name,flush=True)
pd.DataFrame(rows,columns=['모델','방법','시험','벽','밤','정답','예측','조건']).to_pickle(O+f'v2/evG3d10_{name}.pkl')
