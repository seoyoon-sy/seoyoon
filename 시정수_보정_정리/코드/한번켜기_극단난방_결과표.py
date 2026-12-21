"""한번켜기_극단난방학습_PREREG.txt 5절 판정표."""
import pandas as pd, numpy as np, glob
from sklearn.metrics import r2_score
O='/tmp/claude-0/s/676462878000/scratchpad/g/once/'
PH={'VOLTRA 20 ℃ LOCO':[('전체',range(1,31))],'독립 10벽':[('전체',range(1,31))],
    '3D 모사기 18 ℃':[('전체',range(1,31))],'3D 모사기 22 ℃':[('전체',range(1,31))],
    'VOLTRA 비난방':[('비난방 전',[1,2]),('난방 직후',[3]),('안정',range(4,31))],
    '새 난방 시작(2D 모사기, 참고)':[('비난방 전',range(1,12)),('난방 직후',[12]),('안정',range(13,31))]}
A=pd.concat([pd.read_pickle(f) for f in glob.glob(O+'ev_*.pkl')]); rows=[]
for (m,me,se),x in A.groupby(['모델','방법','시험']):
    for pl,ns in PH[se]:
        y=x[x.밤.isin(list(ns))]; e=y.예측-y.정답
        rows.append((se,pl,m,me,r2_score(y.정답,y.예측),np.sqrt((e**2).mean()),e.mean()))
R=pd.DataFrame(rows,columns=['시험','단계','모델','방법','R2','RMSE','평균차이'])
M=R.groupby(['시험','단계','방법'])[['R2','RMSE','평균차이']].mean().unstack('방법')
pd.set_option('display.width',250); print(M.round(4).to_string())
W=M['R2']; on=('VOLTRA 비난방','난방 직후')
others=[('VOLTRA 20 ℃ LOCO','전체'),('독립 10벽','전체'),('VOLTRA 비난방','비난방 전'),('VOLTRA 비난방','안정'),('3D 모사기 18 ℃','전체'),('3D 모사기 22 ℃','전체')]
a=W.loc[on,'M1']>=W.loc[on,'M0']+0.02; d={k:round(W.loc[k,'M1']-W.loc[k,'M0'],4) for k in others}; b=all(v>=-0.02 for v in d.values())
print('(a) 난방 직후 M1-M0 =',round(W.loc[on,'M1']-W.loc[on,'M0'],4),'=>',a); print('(b)',d,'=>',b); print('판정:','M1이 M0를 대신함' if a and b else 'β형(M0) 유지')
with pd.ExcelWriter('/home/user/seoyoon/시정수_보정_정리/결과_실내쪽τ/한번켜기_극단난방학습_결과.xlsx') as w:
    M.round(4).to_excel(w,sheet_name='5모델평균'); R.round(4).to_excel(w,sheet_name='모델별',index=False)
    pd.read_csv(O+'scenes.csv',index_col=0).round(3).to_excel(w,sheet_name='장면16개')
