from common import *
z=pd.read_pickle(O+'an_split.pkl'); K,N,A=z['K'],z['N'],z['A']; D=pd.concat([pd.read_pickle(O+f'fix_{n}.pkl') for n in MOD]); D=D[(D['자료']=='2월')&(D['시험']=='독립 9벽')&(D['방법']=='외기 이력')]
inn=~N['범위 밖'].values; lo=N['벽면 일사 kWh/m2'].values<=2.13; Q=[]
for l,k in (('온도차 안, 일사 안',inn&lo),('온도차 안, 일사 초과',inn&~lo),('온도차 밖, 일사 안',~inn&lo),('온도차 밖, 일사 초과',~inn&~lo)):
    t=D[D['밤'].isin(np.where(k)[0]+1)].groupby('모델',sort=False).apply(lambda g:pd.Series(met(g['정답'],g['예측'])),include_groups=False).reset_index(); t.insert(0,'밤 수',int(k.sum())); t.insert(0,'밤 구분 (1월 범위 기준)',l); Q.append(t)
Q=pd.concat(Q); print(Q.groupby(['밤 구분 (1월 범위 기준)','밤 수'],sort=False)[['R2','RMSE','평균차이']].mean().round(3).to_string()); print(Q[Q['모델']=='2차다항'].round(3).to_string())
i=pd.DataFrame({'설명':['2월_원인_온도차와일사_PREREG.txt 결과. RMSE와 평균차이(예측 Ψ − 정답 Ψ) 단위 W/(m·K). 외기 이력 보정, 독립 9벽, 14 h.','전체 27밤: 비율(일사)만 2월일 때 RMSE가 온도차만 2월일 때보다 커서 더 큰 원인은 비율(일사). 범위 밖 7밤은 5개 모델 평균에서 온도차 쪽이 더 크다.','밤 네 구분 시트는 사후 정리(판정에 안 씀).']})
with pd.ExcelWriter('/home/user/seoyoon/시정수_보정_정리/결과_외기조건/2월_원인_온도차와일사_결과.xlsx') as e:
    i.to_excel(e,sheet_name='설명',index=False); A.reset_index().round(4).to_excel(e,sheet_name='5모델평균',index=False); K.round(4).to_excel(e,sheet_name='모델별',index=False); N.to_excel(e,sheet_name='2월_밤목록',index=False); Q.round(4).to_excel(e,sheet_name='밤네구분',index=False)
