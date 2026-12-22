from common import *
d=pd.read_pickle(O+'an12.pkl')
# 확인 2: 이전 결과와 같은가
a=pd.concat([pd.read_pickle(G+f'indnh/ev_{m}.pkl') for m in MOD]); a=a[a['시험'].str.startswith('독립')]
k=['모델','벽','밤']
for o,n in (('A 보정 없음','보정 없음'),('B 외기 이력만','β 0 (외기 이력만)'),('C 외기 이력 + β','β 0.839 (본 방법)')):
    x=a[a['방법']==o].set_index(k)['예측']; y=d[(d['방법']==n)&d['시험'].str.startswith('T2')].set_index(k)['예측'].reindex(x.index); e=(x-y).abs(); print(n,'T2 이전 결과와 최대 차이',e.groupby('모델').max().round(6).to_dict())
g=pd.concat([pd.read_pickle(G+f'v2/evG3d10_{m}.pkl') for m in MOD]) if os.path.exists(G+f'v2/evG3d10_{MOD[0]}.pkl') else None
if g is not None:
    x=g[g['시험']=='VOLTRA 비난방'].set_index(k)['예측']; y=d[(d['방법']=='β 0.839 (본 방법)')&d['시험'].str.startswith('T1')].set_index(k)['예측'].reindex(x.index); print('T1 이전 결과와 최대 차이',(x-y).abs().groupby('모델').max().round(6).to_dict())
M=d.groupby(['시험','구간','방법','모델'],sort=False).apply(lambda g:pd.Series(met(g['정답'],g['예측']))).reset_index()
A=M.groupby(['시험','구간','방법'],sort=False)[['R2','RMSE','평균차이']].mean().reset_index(); print(A.round(4).to_string())
print(M[M['구간']=='난방 직후'].pivot_table(index=['시험','방법'],columns='모델',values='R2',sort=False).round(3).to_string())
