import pandas as pd, numpy as np, glob, sys
sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import TRAIN,PSI
from sklearn.metrics import r2_score
MO=['2차다항','ANN','KNN3','RF','SVR']
s=pd.concat([pd.read_pickle(f) for f in glob.glob('lagS_*.pkl')])
c=pd.concat([pd.read_pickle(f) for f in glob.glob('lagC_*.pkl')]); c=c[c.방법=='A'].drop(columns='Δt')
e=pd.concat([pd.read_pickle(f) for f in glob.glob('lagE_*.pkl')]); e=e[e.방법.isin(['τ 없음','상이동 고정'])&e.시험.isin(['LOCO','VOLTRA 비난방','독립 10벽','모사 18 ℃ LOCO','모사 22 ℃ LOCO'])]
e['방법']=e.방법.map({'τ 없음':'없음','상이동 고정':'기상청'})
d=pd.concat([s,c,e]); rows=[]
for (m,me,se),x in d.groupby(['모델','방법','시험']):
    phs=[('직후',[3]),('안정',list(range(4,31)))] if se=='VOLTRA 비난방' else [('',list(range(1,31)))]
    for pl,ns in phs:
        y=x[x.밤.isin(ns)]; er=y.예측-y.정답; rows.append((se+pl,m,me,r2_score(y.정답,y.예측),np.sqrt((er**2).mean())))
R=pd.DataFrame(rows,columns=['시험','모델','방법','R2','RMSE']); R.to_excel('/home/user/seoyoon/시정수_보정_정리/결과_상이동/표면옮기기_결과.xlsx',index=False)
R['v']=R.R2.map('{:.3f}'.format)+' ('+R.RMSE.map('{:.3f}'.format)+')'
pd.set_option('display.width',250)
for m in MO: print('==',m); print(R[R.모델==m].pivot_table(index='시험',columns='방법',values='v',aggfunc='first')[['없음','A','S','기상청']].to_string())
W8=sorted(TRAIN,key=lambda s:PSI[s])[-8:]
x=d[(d.시험=='VOLTRA 비난방')&(d.밤>=4)&d.벽.isin(W8)].copy(); x['rel']=(x.예측-x.정답)/x.정답*100
print(x.groupby(['모델','방법']).rel.apply(lambda v:(v.abs()>10).mean()*100).unstack()[['없음','A','S','기상청']].round(1))
print(x.groupby(['모델','방법']).rel.apply(lambda v:v.abs().mean()).unstack()[['없음','A','S','기상청']].round(2))
k=x[x.모델=='KNN3'].pivot_table(index='밤',columns='방법',values='rel').round(1); print(k.loc[[7,10,16,19,13]][['없음','A','S','기상청']])
