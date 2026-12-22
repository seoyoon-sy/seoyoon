"""독립벽_난방직후_PREREG 결과표와 판정."""
import numpy as np, pandas as pd
from sklearn.metrics import r2_score
O='/tmp/claude-0/s/676462878000/scratchpad/g/indnh/'
OUT='/home/user/seoyoon/시정수_보정_정리/결과_실내쪽τ/독립벽_난방직후_결과.xlsx'
MOD=['2차다항','ANN','KNN3','RF','SVR']
d=pd.concat([pd.read_pickle(O+f'ev_{m}.pkl') for m in MOD])
d['구간']=np.select([d['밤']<=2,d['밤']==3],['난방 전','난방 직후'],'안정')
def met(g): e=g['예측']-g['정답']; return pd.Series({'R2':r2_score(g['정답'],g['예측']),'RMSE':np.sqrt((e**2).mean()),'평균차이':e.mean(),'n':len(g)})
M=d.groupby(['시험','구간','방법','모델']).apply(met).reset_index()
A=M.groupby(['시험','구간','방법'])[['R2','RMSE','평균차이']].mean().reset_index()
pd.set_option('display.width',250)
print(A.round(4).to_string())
k=M[(M['시험']=='독립 9벽 (3D 모사기)')&(M['구간']=='난방 직후')].pivot(index='모델',columns='방법',values=['R2','RMSE','평균차이'])
print(k.round(4).to_string())
a=A.set_index(['시험','구간','방법']).loc[('독립 9벽 (3D 모사기)','난방 직후')]
ga=a.loc['C 외기 이력 + β','R2']-a.loc['B 외기 이력만','R2']
nb=int((k[('RMSE','C 외기 이력 + β')]<k[('RMSE','B 외기 이력만')]).sum())
print(f'(가) R2 C-B = {ga:.4f} => {ga>=0.02}'); print(f'(나) RMSE C<B 모델 수 = {nb}/5 => {nb>=4}')
ok=(ga>=0.02) and nb>=4; print('판정:', '통한다' if ok else '기준 미달')
chk=d[d['구간']!='난방 직후'].pivot_table(index=['시험','모델','벽','밤'],columns='방법',values='예측')
print('B, C 비게이트 구간 최대 차이:', float((chk['B 외기 이력만']-chk['C 외기 이력 + β']).abs().max()))
W=d[(d['시험']=='독립 9벽 (3D 모사기)')&(d['구간']=='난방 직후')].pivot_table(index=['벽','정답'],columns=['방법','모델'],values='예측')
with pd.ExcelWriter(OUT) as x:
    pd.DataFrame({'설명':['독립벽_난방직후_PREREG.txt 결과. 학습 VOLTRA 20 ℃ 30벽, 시험 3D 모사기 비난방 장면.',
      'β 0.839, 실내 쪽 시정수 22 h, 외기 이력 22 h, 게이트 2 ℃. 모델 5개, RF random_state 0.',
      '평균차이 = 예측 Ψ - 정답 Ψ (W/(m·K)). 난방 직후 = 밤 3 (9벽 x 1밤).',
      f'판정 (가) R2 C-B = {ga:.4f} (기준 0.02 이상), (나) RMSE C<B 모델 수 {nb}/5 (기준 4 이상) → {"통한다" if ok else "기준 미달"}']}).to_excel(x,sheet_name='설명',index=False)
    A.round(4).to_excel(x,sheet_name='5모델평균',index=False); M.round(4).to_excel(x,sheet_name='모델별',index=False)
    W.round(4).to_excel(x,sheet_name='독립벽 난방직후 벽별')
print('saved')
