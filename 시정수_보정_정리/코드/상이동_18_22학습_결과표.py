import pandas as pd, numpy as np, glob
from sklearn.metrics import r2_score
MO=['2차다항','ANN','KNN3','RF','SVR']
d=pd.concat([pd.read_pickle(f) for f in glob.glob('lagM_*.pkl')]).assign(방법='상이동 13 h')
d2=pd.concat([pd.read_pickle(f) for f in glob.glob('f22m_*.pkl')]).assign(방법='τ 22 h')
d=pd.concat([d,d2])
def ph(g):
    if g=='VOLTRA 비난방': return [('비난방 전',[1,2]),('난방 직후',[3]),('안정',list(range(4,31)))]
    return [('전체',list(range(1,31)))]
rows=[]
for (me,m,t,g),x in d.groupby(['방법','모델','학습','검증']):
    for pl,ns in ph(g):
        y=x[x.밤.isin(ns)]; e=y.예측-y.정답; rows.append((me,m,t,g,pl,r2_score(y.정답,y.예측),np.sqrt((e**2).mean()),e.mean()))
for (me,m,t),x in d[d.검증.str.startswith('LOCO')].groupby(['방법','모델','학습']):
    e=x.예측-x.정답; rows.append((me,m,t,'LOCO 18~22 합침','전체',r2_score(x.정답,x.예측),np.sqrt((e**2).mean()),e.mean()))
for (me,m,t),x in d[d.검증.str.startswith('독립 9벽')].groupby(['방법','모델','학습']):
    e=x.예측-x.정답; rows.append((me,m,t,'독립 9벽 18~22 합침','전체',r2_score(x.정답,x.예측),np.sqrt((e**2).mean()),e.mean()))
R=pd.DataFrame(rows,columns=['방법','모델','학습','검증','단계','R2','RMSE','평균차이'])
R[R.방법=='상이동 13 h'].to_excel('/home/user/seoyoon/시정수_보정_정리/결과_상이동/상이동_18_22학습_결과.xlsx',index=False); R.to_pickle('lagMT.pkl')
pd.set_option('display.width',250)
for me in ['상이동 13 h','τ 22 h']:
    W=R[R.방법==me].assign(v=lambda z:z.R2.map('{:.3f}'.format)+' ('+z.RMSE.map('{:.3f}'.format)+')').pivot_table(index=['검증','단계'],columns=['모델','학습'],values='v',aggfunc='first')
    print('==',me); print(W.to_string())
L=R[R.방법=='상이동 13 h'].pivot_table(index=['검증','단계','모델'],columns='학습',values='R2')
a=sum(L.loc[('LOCO 18~22 합침','전체',m),'18~22 ℃']>=L.loc[('LOCO 20 ℃','전체',m),'20 ℃만']-0.02 for m in MO)
b=[sum(L.loc[(f'LOCO {t} ℃','전체',m),'18~22 ℃']>=L.loc[(f'LOCO {t} ℃','전체',m),'20 ℃만']+0.05 for m in MO) for t in [18,22]]
c=sum(L.loc[('VOLTRA 비난방','안정',m),'18~22 ℃']>=L.loc[('VOLTRA 비난방','안정',m),'20 ℃만']-0.02 for m in MO)
print('a',a,'b',b,'c',c)
