from common import *
z=pd.read_pickle(O+'an_fix.pkl'); print('Model A 대표점 번호',RX['Model A'])
i=pd.DataFrame({'설명':['2월_일사시각수정_PREREG.txt 결과. RMSE와 평균차이(예측 Ψ − 정답 Ψ) 단위 W/(m·K). 3D 모사기로 학습하고 시험함.','판정 1: 통과한 모델 0개. 일사를 바로잡아도 2월에는 그대로 쓸 수 없다.',f"판정 2: 탈락 (2차 다항, 안정적인 밤, 보정 없음 − 외기 이력 R²: {', '.join(f'{k} {v:+.3f}' for k,v in z['g'].items())}).",'1월 R²는 지금 일사(VOLTRA)와 거의 같다. 2월은 좋아지지만 기준에 못 미친다.']})
with pd.ExcelWriter('/home/user/seoyoon/시정수_보정_정리/결과_외기조건/2월_일사시각수정_결과.xlsx') as e:
    i.to_excel(e,sheet_name='설명',index=False); z['C'].reset_index().round(4).to_excel(e,sheet_name='판정1_모델별',index=False); z['Q'].round(4).to_excel(e,sheet_name='밤구분',index=False); z['rr'].round(4).to_excel(e,sheet_name='벽별_비율',index=False)
d=(z['C']['1월 R2']-z['C']['1월 R2 (지금 일사, VOLTRA)']); print('1월 R2 변화 범위',d.min().round(4),d.max().round(4))
