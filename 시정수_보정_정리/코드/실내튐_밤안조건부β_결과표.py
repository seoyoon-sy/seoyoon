import pandas as pd, numpy as np, glob
from sklearn.metrics import r2_score
PH={'LOCO':[('전체',range(1,31))],'독립 10벽':[('전체',range(1,31))],
    'VOLTRA 비난방':[('비난방 전',[1,2]),('난방 직후',[3]),('안정',range(4,31))],
    '새 난방 시작(모사기)':[('비난방 전',range(1,12)),('난방 직후',[12]),('안정',range(13,31))]}
def tab(d,mcol):
    rows=[]
    for (m,me,se),x in d.groupby(['모델',mcol,'시험']):
        for pl,ns in PH[se]:
            y=x[x.밤.isin(list(ns))]; e=y.예측-y.정답
            rows.append((se,pl,m,me,r2_score(y.정답,y.예측),np.sqrt((e**2).mean()),e.mean()))
    return pd.DataFrame(rows,columns=['시험','단계','모델','방법','R2','RMSE','평균차이'])
G=pd.concat([pd.read_pickle(f) for f in glob.glob('evG_*.pkl')])
print('조건 걸린 밤 비율 (시험, 밤별, 30벽 평균, 0이 아닌 밤만):')
gg=G[(G.모델=='RF')&(G.방법=='G0')].groupby(['시험','밤']).조건.mean(); print(gg[gg>0].round(2).to_string())
RG=tab(G,'방법')
N=pd.concat([pd.read_pickle(f) for f in glob.glob('ev_*.pkl')]); N=N[(N.이력=='N')&(N.방법=='없음')]
Oo=pd.concat([pd.read_pickle(f) for f in glob.glob('evO_*.pkl')]); Oo=Oo[Oo.방법=='τ22']
RB=pd.concat([tab(N,'방법').assign(방법='없음'),tab(Oo,'방법').assign(방법='τ22(O)')])
R=pd.concat([RB,RG]); R.to_excel('/home/user/seoyoon/시정수_보정_정리/결과_실내쪽τ/실내튐_밤안조건부β_결과.xlsx',index=False)
W=R.pivot_table(index=['시험','단계','모델'],columns='방법',values='R2')
W['G0−없음']=W['G0']-W['없음']; W['GO−τ22']=W['GO']-W['τ22(O)']
pd.set_option('display.width',250); print(W.round(3).to_string())
for v,b in [('G0','없음'),('GO','τ22(O)')]:
    d=W[v]-W[b]
    a=(d.loc[['LOCO','독립 10벽']].abs()<1e-9).all(); bb=(d.loc[('새 난방 시작(모사기)','난방 직후')]>=0.05).sum()
    c=min(d.loc[(se,ph)].min() for se in ['VOLTRA 비난방','새 난방 시작(모사기)'] for ph in ['비난방 전','안정'])
    print(v,'a',a,'b',bb,'/5','c 최소변화 %.3f'%c,'=>','된다' if a and bb>=4 and c>=-0.02 else '안 된다')
X=R[(R.시험.isin(['VOLTRA 비난방','새 난방 시작(모사기)']))&(R.단계=='난방 직후')].pivot_table(index=['시험','모델'],columns='방법',values=['RMSE','평균차이'])
print(X.round(3).to_string())
