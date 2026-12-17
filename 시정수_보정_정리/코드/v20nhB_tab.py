import sys; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
import paper2 as P, pandas as pd, numpy as np, glob
from sklearn.metrics import r2_score
d=pd.concat([pd.read_pickle(f) for f in glob.glob(P.G+'v20nhB_*.pkl')])
rows=[]
for (m,t,b),x in d.groupby(['모델','트랙','방법']):
    for pl,ns in P.PH+[('전체',list(range(30)))]:
        y=x[x.밤.isin(ns)]; e=y.예측-y.정답; rows.append((t,m,b,pl,r2_score(y.정답,y.예측),np.sqrt((e**2).mean()),e.mean()))
R=pd.DataFrame(rows,columns=['트랙','모델','방법','단계','R2','RMSE','평균차이'])
for c in ['R2','RMSE','평균차이']:
    print('==',c); print(R.pivot_table(index=['트랙','모델'],columns=['단계','방법'],values=c).reindex(columns=['Non heating','Heating','Stabilized heating','전체'],level=0).round(3 if c=='R2' else 4).to_string())
W=R[R.트랙=='트랙1 22h'].pivot_table(index='모델',columns=['단계','방법'],values='R2')
dh=W[('Heating','B 실내쪽 포함')]-W[('Heating','A 바깥쪽만')]
dn=W[('Non heating','B 실내쪽 포함')]-W[('Non heating','A 바깥쪽만')]
ds=W[('Stabilized heating','B 실내쪽 포함')]-W[('Stabilized heating','A 바깥쪽만')]
print('난방직후 변화',dh.round(3).to_dict()); print('비난방전 변화',dn.round(3).to_dict()); print('안정 변화',ds.round(3).to_dict())
ok=(dh>=0.05).sum()>=4 and (dn>=-0.02).all() and (ds>=-0.02).all(); print('사전기준 판정:', '성공' if ok else '실패')
R.to_excel('/home/user/seoyoon/시정수_보정_정리/결과_실내쪽τ/실내쪽τ_비난방_단계별.xlsx',index=False)
