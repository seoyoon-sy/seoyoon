"""이미 계산한 예측(독립 9벽, 2월)을 학습 온도차 범위 안과 밖으로 나눠 1월만 학습과 1+2월 학습(새 밤)을 비교. 새 학습 없음."""
import sys; sys.argv=['x','x']
from an_solfix import *
A=pd.read_pickle(O+'an_solfix_main.pkl')['D']; A=A[(A['시험']=='독립 9벽')&(A['달']=='2월')].assign(학습='1월만'); Bm=pd.read_pickle(O+'an_solfix_multi.pkl')['D']; Bm=Bm[Bm['달']=='2월'].assign(학습='1+2월')
K=['P0 기온, τ 22 h','S2 기온+일사, 지연 9 h + τ 16.5 h']; D=pd.concat([A,Bm]); D=D[D['이력'].isin(K)]; print('밤 번호',sorted(D['밤'].unique())[:2],D.groupby(['학습','이력','모델']).size().unique())
ot=(dn<dn[:30].min())|(dn>dn[:30].max()); D['범위']=np.where(ot[D['밤']],'밖 7밤','안 20밤'); print('밖 밤 수',ot[30:].sum(),'온도차',np.sort(dn[30:][ot[30:]]).round(1))
M=D.groupby(['이력','학습','범위','모델'],sort=False).apply(f,include_groups=False); print(M.groupby(level=[0,1,2],sort=False)[['R2','RMSE','평균차이']].mean().round(3).to_string()); print(M[['R2','RMSE']].unstack('모델').round(3).to_string())
D['se']=(D['예측']-D['정답'])**2; s=D.groupby(['이력','학습','범위'])['se'].sum().unstack(); print('제곱오차 중 범위 밖 몫',(s['밖 7밤']/s.sum(axis=1)).round(2).to_dict())
M.round(4).reset_index().to_excel('/home/user/seoyoon/시정수_보정_정리/결과_외기조건/2월_범위안밖_학습비교.xlsx',index=False)
