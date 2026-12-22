"""분석 4: 보정에 넣는 기상청 외기 K가 벽이 실제로 겪은 외기 To와 다를 때. 결과_외기조건/외기자료_어긋남_PREREG.txt 그대로. 학습은 하지 않고 저장한 모델로 예측만 한다."""
import sys; _m=sys.argv[1]
from common import *
def shift(To,L): i=np.clip(np.arange(len(To))-L,0,len(To)-1); return To[i]                # K(t)=To(t-L), 끝은 첫/마지막 값으로 채움
def amp(To,f): m=pd.Series(To).rolling(24,center=True,min_periods=1).mean().values; return m+(To-m)*f
def ar(n,sd,seed):
    r=np.random.default_rng(seed); e=np.empty(n); e[0]=r.normal(0,sd); w=r.normal(0,sd*np.sqrt(1-0.9**2),n)
    for t in range(1,n): e[t]=0.9*e[t-1]+w[t]
    return e
SC=[('없음','어긋남 없음',0,lambda T:T)]
SC+=[('일정한 차이 (℃)',f'{b:+d}',0,lambda T,b=b:T+b) for b in (-3,-2,-1,1,2,3)]
SC+=[('시간 어긋남 (h)',f'{l:+d}',0,lambda T,l=l:shift(T,l)) for l in (-3,-2,-1,1,2,3)]
SC+=[('하루 진폭 (배)',f'{f}',0,lambda T,f=f:amp(T,f)) for f in (0.8,1.2)]
SC+=[('시간별 흔들림 (℃)',f'{sd}',s,lambda T,sd=sd,s=s:T+ar(len(T),sd,s)) for sd in (1,2) for s in range(10)]
SC+=[('겹친 경우 (℃)',f'{b:+d}, 흔들림 1',s,lambda T,b=b,s=s:T+b+ar(len(T),1,s)) for b in (-2,2) for s in range(10)]
al=1-np.exp(-1/TAU)
def hist(K,To,way):
    """밤마다 외기 이력 평균(밤x14). 방식 1, 2: 밤 시작 전은 K(방식 2는 밤 평균 차이만큼 옮김), 밤에는 현장 To. 방식 3: 모두 K."""
    e=emaf(K,TAU)
    if way==3: return e[I]
    s=(To[I]-K[I]).mean(1) if way==2 else np.zeros(len(I))
    E=np.empty(I.shape); p=e[I[:,0]-1]+s
    for j in range(I.shape[1]): p=(1-al)*p+al*To[I[:,j]]; E[:,j]=p
    return E
def run(n):
    M=load(n); rows=[]
    SETS=[('교차검증 30벽',TRAIN,VD['normal'],RT),('독립 10벽',TEST,VD['test'],RX),('비난방 30벽',TRAIN,VD['nh'],RT)]
    for lab,S,src,rep in SETS:
        for s in S:
            c,r=src[s],rep[s]; To=c['Tout']; X={'A':[], 'H':[]}; key={'A':[], 'H':[]}
            X['A'].append(feat(c,r,'A')); key['A'].append(('방식 1, 2 기준','없음','어긋남 없음',0))
            for kind,lev,seed,f in SC:
                K=f(To)
                for w in (1,2,3):
                    X['H'].append(feat(c,r,'H',To_night=K[I] if w==3 else None,Eo=hist(K,To,w))); key['H'].append((f'방식 {w}',kind,lev,seed))
                X['A'].append(feat(c,r,'A',To_night=K[I])); key['A'].append(('방식 3 기준',kind,lev,seed))
            if (kind0:=X['H'][:3]): 
                for x in kind0: assert np.abs(x-feat(c,r,'H')).max()<1e-9                  # 어긋남이 없으면 본 방법과 같아야 한다
            for m in 'AH':
                p=M[(m,s if s in TRAIN else None)].predict(np.vstack(X[m])).reshape(-1,30)
                for k,q in zip(key[m],p): rows.append((lab,*k,s,PSI[s],q))
    d=pd.DataFrame(rows,columns=['시험','방식','종류','크기','시드','벽','정답','예측30밤']); out=[]
    for (lab,w,ki,le,se),g in d.groupby(['시험','방식','종류','크기','시드'],sort=False):
        P=np.stack(g['예측30밤'].values); Y=np.repeat(g['정답'].values[:,None],30,1)
        parts=[('전체',slice(0,30))] if lab!='비난방 30벽' else [('난방 전',slice(0,2)),('난방 직후',slice(2,3)),('안정',slice(3,30))]
        for q,sl in parts: out.append(dict(모델=n,시험=lab,구간=q,방식=w,종류=ki,크기=le,시드=se,**met(Y[:,sl].ravel(),P[:,sl].ravel())))
    pd.DataFrame(out).to_pickle(O+f'an4_{n}.pkl'); print(n,len(out),flush=True)
if __name__=='__main__': run(_m)
