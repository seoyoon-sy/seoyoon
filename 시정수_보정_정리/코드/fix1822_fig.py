import sys; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
import paper2 as P, pandas as pd, numpy as np
L=[]
for c in ['2차다항','RF','KNN3','ANN','SVR']:
    d=pd.read_pickle(P.G+f'fix1822_{c}.pkl'); d['학습']='VOLTRA 20 ℃만'; d['구간']='14h'; L.append(d)
P.ALL=pd.concat(L); P.TAG.update({'τ 22 h':'tau22'}); P.TRN['VOLTRA 20 ℃만']='trainVOLTRA20'
VS={'학습벽 LOCO 모사 18 ℃':'LOCO_emu18C','학습벽 LOCO 모사 22 ℃':'LOCO_emu22C','독립 9벽 모사 18 ℃':'Indep9_emu18C','독립 9벽 모사 22 ℃':'Indep9_emu22C'}
P.VAL.update(VS); P.O='/home/user/seoyoon/시정수_보정_정리/결과_실내온도18_22/'
for t in ['τ 22 h','τ 없음']:
    for v in VS: P.parity5(t,'14h','VOLTRA 20 ℃만',v)
A=P.ALL; rows=[]
for (m,t,v),d in A.groupby(['모델','τ','검증']):
    r2,rm,mp=P.stats(d); rows.append((m,t,v,r2,(d.예측-d.정답).mean()))
R=pd.DataFrame(rows,columns=['모델','τ','검증','R2','평균차이'])
for k in ['R2','평균차이']:
    print(R.pivot_table(index=['검증','τ'],columns='모델',values=k,sort=False).round(4 if k=='평균차이' else 3).to_string())
with pd.ExcelWriter('/home/user/seoyoon/시정수_보정_정리/결과_실내온도18_22/실내온도18_22_독립검증_모사기.xlsx') as w:
    R.pivot_table(index=['검증','τ'],columns='모델',values='R2',sort=False).round(3).to_excel(w,sheet_name='R2')
    R.pivot_table(index=['검증','τ'],columns='모델',values='평균차이',sort=False).round(4).to_excel(w,sheet_name='평균차이(예측-정답)')
