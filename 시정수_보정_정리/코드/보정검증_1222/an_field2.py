"""현장조건_어긋남_PREREG.txt [추가]: 모사기 일사 0 계산(4벽)으로 확인, 결과 저장."""
from an_field import *
rows=[]; W4=list(NS)
for n in MOD:
    for s in W4:
        tr=[x for x in TRAIN if x!=s]; c=NS[s]; assert np.abs(c['Tout']-T0).max()==0; q=(c['Tp']-c['T'][:,RT[s]])[II]
        for m,kk in (('M0 보정 없음','보정 없음'),('M1 외기 이력','외기 이력'),('M3 햇빛 앎','K2')):
            g=MODELS[n]().fit(np.vstack([Z(x,kk)[:30] for x in tr]),np.concatenate([np.full(30,PSI[x]) for x in tr])); rows+=[(m,n,'1월' if i<30 else '2월',s,PSI[s],v) for i,v in enumerate(g.predict(zf(q,m,0.0,0)))]
D=pd.DataFrame(rows,columns=['방법','모델','달','벽','정답','예측']); M2=D.groupby(['달','모델','방법'],sort=False).apply(lambda g:pd.Series(met(g['정답'],g['예측'])),include_groups=False); print(M2[['RMSE','평균차이','R2']].unstack('방법').round(3).to_string())
z=pd.read_pickle(O+'an_field.pkl'); 
with pd.ExcelWriter('/home/user/seoyoon/시정수_보정_정리/결과_외기조건/현장조건_어긋남_결과.xlsx') as e:
    pd.DataFrame({'설명':['현장조건_어긋남_PREREG.txt 결과. 학습 1월 VOLTRA, 한 벽체씩 빼기, 기상은 엑셀 그대로. RMSE와 평균차이(예측 Ψ − 정답 Ψ) 단위 W/(m·K).','가상 현장 밤 평균 오차 중앙값: 1월 1.8 %, 2월 3.9 %. 기준 3 %를 넘은 2월은 쓰지 않는다(시트에는 1월만 넣음).','M3은 그 벽이 흡수한 햇빛을 안다고 할 때이다.']}).to_excel(e,sheet_name='설명',index=False); z['M'].loc['1월'].round(4).reset_index().to_excel(e,sheet_name='가상현장_1월',index=False); M2.round(4).reset_index().to_excel(e,sheet_name='모사기_일사0_4벽',index=False)
