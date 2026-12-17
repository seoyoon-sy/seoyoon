import pandas as pd, numpy as np, glob
from sklearn.metrics import r2_score
O='/tmp/claude-0/s/676462878000/scratchpad/g/step/'
d=pd.concat([pd.read_pickle(f) for f in glob.glob(O+'evalC_*.pkl')])
PH={'VOLTRA 비난방':[('비난방 전',[1,2]),('난방 직후',[3]),('안정',list(range(4,31)))],'새 난방 시작(모사기)':[('비난방 전',list(range(1,12))),('난방 직후',[12]),('안정',list(range(13,31)))]}
rows=[]
for (m,me,se),x in d.groupby(['모델','방법','시험']):
    for pl,ns in PH[se]:
        y=x[x.밤.isin(ns)]; e=y.예측-y.정답; rows.append((se,pl,m,me,r2_score(y.정답,y.예측),np.sqrt((e**2).mean()),e.mean()))
R=pd.DataFrame(rows,columns=['시험','단계','모델','방법','R2','RMSE','평균차이'])
for c in ['R2','평균차이']:
    print('==',c); print(R.pivot_table(index=['시험','모델'],columns=['단계','방법'],values=c).reindex(columns=['비난방 전','난방 직후','안정'],level=0).round(3).to_string())
ok=True; msg=[]
for se in PH:
    W=R[R.시험==se].pivot_table(index='모델',columns=['단계','방법'],values='R2')
    dh=W[('난방 직후','C벽별')]-W[('난방 직후','A')]; dn=W[('비난방 전','C벽별')]-W[('비난방 전','A')]; ds=W[('안정','C벽별')]-W[('안정','A')]
    msg.append((se,dh.round(3).to_dict(),dn.round(3).to_dict(),ds.round(3).to_dict()))
    if se=='새 난방 시작(모사기)': ok&=(dh>=0.05).sum()>=4
    ok&=(dn>=-0.02).all() and (ds>=-0.02).all()
for x in msg: print(x)
print('사전기준 판정:','성공' if ok else '실패')
R.to_excel('/home/user/seoyoon/시정수_보정_정리/결과_실내쪽τ/실내튐보정_결과.xlsx',index=False)
