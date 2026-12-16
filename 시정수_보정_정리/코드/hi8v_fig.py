import sys; sys.argv=['x','none','x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
import hi8_cmp as Hc, pandas as pd, numpy as np, inspect
src=inspect.getsource(Hc.fig8).replace("+({'τ 없음':'no τ','τ 24 h':'τ = 24 h','벽별 τ':'per-wall τ'}[tau])","+'trained VOLTRA 20 °C only (2 inputs)'")
exec(src,Hc.__dict__)
Hc.O3='/home/user/seoyoon/논문그림_실내온도18_22/VOLTRA20학습_벽별시정수/'; Hc.TAG['per']='trainVOLTRA20'
Hc.EN.update({'τ 없음':'No τ','벽별 τ':'Per-wall τ'}); Hc.FN.update({'τ 없음':'noTau','벽별 τ':'tauWall'})
# 확인: 밤 예측이 v20 결과와 같은지
for m in ['SVR','ANN','RF','KNN3']:
    R=pd.read_pickle(Hc.G+f'hi8v_{m}.pkl'); v=pd.read_pickle(Hc.G+f'v20_{m}.pkl'); v=v[(v.τ=='wall')&(v.검증=='비난방')]
    d=max(np.abs(r['밤']-v[v.벽==r['벽']].sort_values('밤').예측.values).max() for r in R if r['학습']=='벽별 τ'); print(m,'v20 대비 최대차',d)
    Hc.fig8(m,'14h','per',('τ 없음','벽별 τ'),R)
S=pd.DataFrame(Hc.rows,columns=['모델','구간','τ','학습','벽','정답Ψ','MAPE_시간별(%)','MAPE_밤평균(%)','RMSE_밤평균','축밖_시간수']).drop(columns='τ').rename(columns={'학습':'τ'})
S.to_excel(Hc.O3+'높은8벽_비난방_수치.xlsx',index=False); print(S.groupby(['모델','τ'])[['MAPE_시간별(%)','MAPE_밤평균(%)']].mean().round(2).to_string())
