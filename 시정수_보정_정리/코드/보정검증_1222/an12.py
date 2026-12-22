"""분석 1(β 민감도), 분석 2(벽별 β). 학습 30벽: VOLTRA 비난방, 독립 9벽: 3D 모사기 비난방. β_민감도_벽별_열용량_PREREG.txt"""
from common import *
import hashlib
IND=pd.read_pickle(G+'indnh/emu3d_indnh.pkl'); F30=pd.read_pickle(G+'step/fit30_3d_10.pkl')
def part(k): return pd.read_pickle(O+'part/'+hashlib.md5(repr(k).encode()).hexdigest()[:12]+'.pkl')[1]
# 확인 1: 이번 생성기가 기존 3D 계단 결과와 같은가
old=[v for k,v in pd.read_pickle(G+'step/step30_3d_10.pkl').items() if k[0]==TRAIN[0]][0]; new=part((TRAIN[0],'step',1))
print('계단 재현 최대 차이 ℃',np.abs(old['T']-new['T']).max(),np.abs(old['Tp']-new['Tp']).max())
def fitb(c,r):
    dTs=c['Tp']-c['T'][:,r]; dT=c['Tin']-c['Tout']; q=dTs/dT; y=q/q[600:].mean()-1; h=np.arange(241,441); best=None
    for ti in range(1,121):
        x=(c['Tin']-emaf(c['Tin'],ti))/dT; b=(x[h]@y[h])/(x[h]@x[h]); sse=((y[h]-b*x[h])**2).sum()
        if best is None or sse<best[0]: best=(sse,ti,b)
    return best[1],best[2],1-best[0]/((y[h]-y[h].mean())**2).sum()
if __name__=='__main__':
    F9=pd.DataFrame({s:fitb(part((s,'step',1)),RX[s]) for s in TE9},index=['τ_i','β','맞춤 R2']).T; F9['Ψ']=[PSI[s] for s in F9.index]; F9['대표점']=[int(RX[s]) for s in F9.index]
    print(F9.round(3).to_string()); F9.to_pickle(O+'fit9_10.pkl')
    WB={**{s:(F30.loc[s,'β'],int(F30.loc[s,'τ_i'])) for s in TRAIN},**{s:(F9.loc[s,'β'],int(F9.loc[s,'τ_i'])) for s in TE9}}
    CASES=[('보정 없음','A',0,22),('β 0 (외기 이력만)','H',0,22),('β 0.695','H',0.695,22),('β 0.839 (본 방법)','H',0.839,22),('β 1.156','H',1.156,22),('벽별 β, τ_i','H',None,None)]
    rows=[]
    for n in MOD:
        M=load(n)
        for lab,m,b,ti in CASES:
            for T_,S,src,rep in (('T1 학습 30벽 (VOLTRA)',TRAIN,VD['nh'],RT),('T2 독립 9벽 (3D 모사기)',TE9,{s:IND[(s,'nh')] for s in TE9},RX)):
                for s in S:
                    bb,tt=(b,ti) if b is not None else WB[s]
                    p=M[(m,s if s in TRAIN else None)].predict(feat(src[s],rep[s],m,bb,tt))
                    rows+=[(T_,lab,n,s,k+1,PH[k],PSI[s],p[k]) for k in range(30)]
    d=pd.DataFrame(rows,columns=['시험','방법','모델','벽','밤','구간','정답','예측']); d.to_pickle(O+'an12.pkl')
