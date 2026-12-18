import pandas as pd, numpy as np, glob
from sklearn.metrics import r2_score
MO=['2차다항','ANN','KNN3','RF','SVR']
c=pd.concat([pd.read_pickle(f) for f in glob.glob('lagC_*.pkl')])
c['방법']=c.방법.map({'A':'A 나눠쓰기(Δt 10, 04~07시)','B':'B 앞부분고정(Δt 13, 14 h)'}); c=c.drop(columns='Δt')
e=pd.concat([pd.read_pickle(f) for f in glob.glob('lagE_*.pkl')]); e=e[e.방법.isin(['τ 없음','상이동 고정'])&e.시험.isin(['LOCO','VOLTRA 비난방','독립 10벽','모사 18 ℃ LOCO','모사 22 ℃ LOCO'])]
e['방법']=e.방법.map({'τ 없음':'τ 없음 14 h','상이동 고정':'상이동 13 h 기상청'})
d=pd.concat([c,e]); rows=[]
for (m,me,se),x in d.groupby(['모델','방법','시험']):
    phs=[('비난방 전',[1,2]),('난방 직후',[3]),('안정',list(range(4,31)))] if se=='VOLTRA 비난방' else [('전체',list(range(1,31)))]
    for pl,ns in phs:
        y=x[x.밤.isin(ns)]; er=y.예측-y.정답; rows.append((se,pl,m,me,r2_score(y.정답,y.예측),np.sqrt((er**2).mean()),er.mean()))
R=pd.DataFrame(rows,columns=['시험','단계','모델','방법','R2','RMSE','평균차이']); R.to_excel('/home/user/seoyoon/시정수_보정_정리/결과_상이동/기상청없음_상이동_결과.xlsx',index=False)
ME=['τ 없음 14 h','A 나눠쓰기(Δt 10, 04~07시)','B 앞부분고정(Δt 13, 14 h)','상이동 13 h 기상청']
R['v']=R.R2.map('{:.3f}'.format)+' ('+R.RMSE.map('{:.3f}'.format)+')'
pd.set_option('display.width',260)
for m in MO:
    print('==',m); print(R[R.모델==m].pivot_table(index=['시험','단계'],columns='방법',values='v',aggfunc='first')[ME].to_string())
L=R.pivot_table(index=['시험','단계','모델'],columns='방법',values='R2')
for me in ME[1:3]:
    a=all(sum(L.loc[(se,'전체',m),me]>=L.loc[(se,'전체',m),ME[0]]-0.01 for m in MO)>=4 for se in ['LOCO','독립 10벽'])
    b=all(sum(L.loc[(f'모사 {t} ℃ LOCO','전체',m),me]>=L.loc[(f'모사 {t} ℃ LOCO','전체',m),ME[0]]+0.05 for m in MO)>=4 for t in [18,22])
    cc=sum(L.loc[('VOLTRA 비난방','안정',m),me]>=L.loc[('VOLTRA 비난방','안정',m),ME[0]]-0.02 for m in MO)==5
    print(me,'a',a,'b',b,'c',cc,'=>','쓸 수 있다' if a and b and cc else '쓸 수 없다')
print(R[R.시험.str.contains('18|22')].pivot_table(index=['시험','모델'],columns='방법',values='평균차이')[ME].round(3))
