"""다섯 시험(교차검증 20 ℃, 독립 10벽, 비난방, 18 ℃, 22 ℃)의 예측값. 모델은 1월 VOLTRA 20 ℃로 학습해 저장한 것만 쓴다. β, τ_i는 인수로 바꿀 수 있다."""
import sys; ARG=sys.argv[1:]; sys.argv=['x']
from common import *
B=float(ARG[0]) if ARG else B0; TI=float(ARG[1]) if len(ARG)>1 else 22
E=pd.read_pickle(G+'emu3d_all.pkl'); rows=[]
SETS=[('LOCO 20',[(s,VD['normal'][s],RT[s],s) for s in TRAIN]),('Independent',[(s,VD['test'][s],RX[s],None) for s in TEST]),('Non-heating',[(s,VD['nh'][s],RT[s],s) for s in TRAIN]),('18',[(s,E[(s,18)],RT[s],s) for s in TRAIN]),('22',[(s,E[(s,22)],RT[s],s) for s in TRAIN])]
def job(n):
    M=load(n); r=[]
    for t,L_ in SETS:
        for s,c,rep,key in L_:
            for m,a,b in (('None','A',0),('Outdoor','H',0),('Outdoor+beta','H',B)): r+=[(t,m,n,s,k+1,PH[k],PSI[s],v) for k,v in enumerate(M[(a,key)].predict(feat(c,rep,a,b,TI)))]
    return pd.DataFrame(r,columns=['시험','방법','모델','벽','밤','구간','정답','예측'])
if __name__=='__main__':
    import multiprocessing as mp
    with mp.Pool(4) as p: D=pd.concat(p.map(job,MOD,chunksize=1))
    D.to_pickle(O+'ev_five.pkl'); f=lambda g:pd.Series(met(g['정답'],g['예측'])); M=D.groupby(['시험','모델','방법'],sort=False).apply(f,include_groups=False)
    print('β',B,'τ_i',TI); print(M[['R2','RMSE','평균차이']].unstack('방법').round(3).to_string())
    x=D[D['시험']=='Non-heating'].groupby(['구간','모델','방법'],sort=False).apply(f,include_groups=False); print(x[['R2','RMSE','평균차이']].unstack('방법').round(3).to_string())
    c=D[D['시험'].isin(['LOCO 20','Independent','18','22'])].pivot_table(index=['시험','모델','벽','밤'],columns='방법',values='예측'); print('실내 일정 시험에서 β 유무 차이',np.abs(c['Outdoor']-c['Outdoor+beta']).max())
    y=D[(D['시험']=='Independent')&(D['벽']!='Model A')].groupby(['모델','방법'],sort=False).apply(f,include_groups=False); print('독립, Model A 제외'); print(y[['R2','RMSE']].unstack('방법').round(3).to_string())
