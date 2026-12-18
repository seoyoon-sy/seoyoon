"""야간 측정 구간 4~7 h 민감도, 보정 없음 (사전등록: 결과_측정구간/측정구간_4_7h_PREREG.txt).
사용: python winS.py 모델 [조각번호 조각수]"""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; A_=list(sys.argv); sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
WINS=[(st,L) for L in [1,2,3,8,9,10,11,12,13] for st in range(0,14-L+1)]       # st: 18시부터 몇 시간 뒤 시작
def lab(st,L): return f'{(18+st)%24:02d}~{(18+st+L-1)%24:02d}시 ({L} h)'
def IX(st,L): return np.array([[n*24+18+st+k for k in range(L)] for n in range(30)])
def rep(c,I): am=c['T'][I.ravel()].argmin(1); v,n=np.unique(am,return_counts=True); return v[n.argmax()]
def feat(c,r,I): dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]; return np.c_[dT[I].mean(1),dTs[I].mean(1)]
assert all(n*24+18+st+L-1<744 for st,L in WINS for n in [29])
if __name__=='__main__':
    name=A_[1]; k,K=(int(A_[2]),int(A_[3])) if len(A_)>3 else (0,1)
    rows=[]
    for j,(st,L) in enumerate(WINS):
        if j%K!=k: continue
        I=IX(st,L); RT={s:rep(VD['normal'][s],I) for s in TRAIN}; RX={s:rep(VD['test'][s],I) for s in TEST}
        FN={s:feat(VD['normal'][s],RT[s],I) for s in TRAIN}
        for s in TRAIN:
            tr=[x for x in TRAIN if x!=s]
            assert all(x in VD['normal'] for x in tr)          # 학습은 VOLTRA 20 ℃만, 비난방 데이터는 학습에 쓰지 않음
            m=MODELS[name]().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
            for se,c,r in [('LOCO',VD['normal'][s],RT[s]),('VOLTRA 비난방',VD['nh'][s],RT[s])]+[(f'모사 {l} ℃ LOCO',EM[(s,l)],rep(EM[(s,l)],I)) for l in [18,22]]:
                for n,p in enumerate(m.predict(feat(c,r,I))): rows.append((name,lab(st,L),L,st,se,s,n+1,PSI[s],p))
        m=MODELS[name]().fit(np.vstack([FN[x] for x in TRAIN]),np.repeat([PSI[x] for x in TRAIN],30))
        for s in TEST:
            for n,p in enumerate(m.predict(feat(VD['test'][s],RX[s],I))): rows.append((name,lab(st,L),L,st,'독립 10벽',s,n+1,PSI[s],p))
        print(name,lab(st,L),flush=True)
    pd.DataFrame(rows,columns=['모델','구간','길이','시작','시험','벽','밤','정답','예측']).to_pickle(f'winS2_{name}_{k}.pkl')
