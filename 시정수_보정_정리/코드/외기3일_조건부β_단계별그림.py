"""외기 3일 + 그 밤 실내만 쓰는 방법(τ22 + 조건부 β, 사전등록 실내튐_밤안조건부β_PREREG.txt의 GO) 단계별 산점도.
학습 VOLTRA 20 ℃ 30벽, 학습벽 LOCO, 시험 VOLTRA 비난방. 예측값은 v2/evG_*.pkl(이미 계산된 값)을 그대로 씀."""
import sys; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
import paper2 as P, pandas as pd
G='/tmp/claude-0/s/676462878000/scratchpad/g/v2/'; L=[]
for m in ['SVR','ANN','RF','KNN3','2차다항']:
    d=pd.read_pickle(G+f'evG_{m}.pkl'); d=d[(d.방법=='GO')&(d.시험=='VOLTRA 비난방')].copy()
    d['밤']=d['밤']-1; d['검증']='비난방 (VOLTRA)'; d['τ']='τ22+조건부β'; d['구간']='14h'; d['학습']='VOLTRA 20 ℃'; L.append(d)
P.ALL=pd.concat(L); P.TAG['τ22+조건부β']='tau22_condBeta_weather3d'; P.TRN['VOLTRA 20 ℃']='trainVOLTRA20'
P.O='/home/user/seoyoon/시정수_보정_정리/결과_외기3일_최고/'
P.phase('τ22+조건부β','14h','VOLTRA 20 ℃',[('SVR','SVR'),('ANN','ANN'),('RF','RF'),('KNN (k = 3)','KNN3')],'SVR_ANN_RF_KNN')
rows=[]
for m in ['SVR','ANN','RF','KNN3','2차다항']:
    for pl,n in P.PH:
        d=P.ALL[(P.ALL.모델==m)&P.ALL.밤.isin(n)]; r=P.stats(d); e=(d.예측-d.정답).mean()
        rows.append((m,pl,round(r[0],4),round(r[1],4),round(e,4),round(r[2],2),len(d)))
S=pd.DataFrame(rows,columns=['모델','단계','R2','RMSE','평균차이(예측-정답)','MAPE(%)','점 수']); print(S.to_string())
S.to_excel(P.O+'외기3일_조건부β_단계별_수치.xlsx',index=False)
