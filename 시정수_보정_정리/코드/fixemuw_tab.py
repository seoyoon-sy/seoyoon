import pandas as pd, numpy as np, glob
from sklearn.metrics import r2_score
d=pd.concat([pd.read_pickle(f) for f in glob.glob('fixemuw_*.pkl')])
d['e']=d['예측']-d['정답']
g=d.groupby(['검증','τ','모델','실내'])
R=g.apply(lambda x:r2_score(x['정답'],x['예측'])).unstack('실내').round(3)
B=g['e'].mean().unstack('실내').round(4)
T=pd.read_pickle('fix1822w_tau.pkl')
order={'τ 없음':0,'22 h 고정':1,'벽별 τ':2}
def srt(x): return x.reset_index().sort_values(['검증','τ','모델'],key=lambda c:c.map(order) if c.name=='τ' else c).set_index(['검증','τ','모델'])
R=srt(R); B=srt(B); print(R.to_string()); print(B.to_string())
O='/home/user/seoyoon/시정수_보정_정리/결과_실내온도18_22/모사기20학습_실내온도18_22_벽별τ.xlsx'
tt=T.unstack(); 
with pd.ExcelWriter(O) as w:
    R.to_excel(w,sheet_name='R2'); B.to_excel(w,sheet_name='평균차이(예측-정답)'); tt.to_excel(w,sheet_name='벽별τ(h)')
