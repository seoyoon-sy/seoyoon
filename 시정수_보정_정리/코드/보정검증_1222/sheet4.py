"""분석 4 결과표와 판정: 외기자료_어긋남_PREREG.txt"""
from tab4 import *
OUT='/home/user/seoyoon/시정수_보정_정리/결과_외기조건/외기자료_어긋남_결과.xlsx'
D={'방식 1':'측정하는 밤은 현장 외기 센서, 그 전 이력은 기상청 그대로','방식 2':'방식 1과 같되, 측정한 밤 14 h의 평균 차이(현장 − 기상청)만큼 기상청 이력을 옮김','방식 3':'외기 센서 없이 밤 ΔT와 이력 모두 기상청'}
v=[]
for w,g in J.groupby('방식'):
    ok=g['가']&g['나']; bad=g[~ok]
    v.append(dict(방식=w,설명=D[w],**{'판정 항목 수':len(g),'(가) 보정 없음보다 높음':int(g['가'].sum()),'(나) 어긋남 없을 때보다 0.05 넘게 낮지 않음':int(g['나'].sum()),'둘 다 지킨 항목':int(ok.sum())},
      판정='버틴다' if ok.all() else '기준 미달',**{'못 지킨 항목':'; '.join(f"{a} {k} {l}: R² {r:.4f} (보정 없음 {b:.4f}, 어긋남 없음 {e:.4f})" for a,k,l,r,b,e in zip(bad['시험구간'],bad['종류'],bad['크기'],bad['R2'],bad['보정 없음'],bad['어긋남 없음']))}))
v=pd.DataFrame(v); print(v.drop(columns='설명').to_string())
c=['시험','구간','방식','종류','크기','R2','RMSE','평균차이']
P=lambda col:R.pivot_table(index=['종류','크기'],columns=['시험구간','방식'],values=col,sort=False).round(4)
with pd.ExcelWriter(OUT) as x:
    pd.DataFrame({'설명':['외기자료_어긋남_PREREG.txt 결과. 벽이 실제로 겪은 외기는 그대로 두고, 보정에 넣는 기상청 외기 K만 어긋나게 했다.',
      '학습: VOLTRA 1월 실내 20 ℃ 학습 30벽, 어긋남 없는 외기. 시험: VOLTRA 교차검증(벽 하나 빼기), 독립 10벽, 비난방 30벽(벽 하나 빼기).',
      '외기 이력 22 h, β 0.839, 실내 쪽 22 h, 게이트 2 ℃. 모델 5개(2차다항, ANN, KNN3, RF random_state 0, SVR)의 평균. 다시 학습하지 않았다.',
      '일정한 차이 b: K = 실제 외기 + b. 시간 어긋남 L: K(t) = 실제 외기(t − L). 하루 진폭: 앞뒤 24 h 이동평균에 대한 일교차 성분의 배율. 시간별 흔들림: 1시간 상관 0.9, 10번 평균.',
      '평균차이 = 예측 Ψ − 정답 Ψ (W/(m·K)). RMSE 단위 W/(m·K).',
      '방식 2에서 일정한 차이는 정의상 완전히 지워진다. 가상의 어긋남이며, 실제 기상청과 현장을 함께 잰 자료가 아니다.']}).to_excel(x,sheet_name='설명',index=False)
    v.to_excel(x,sheet_name='판정',index=False)
    for a,b in (('R2','R2'),('RMSE','RMSE'),('평균차이','평균차이')): P(a).to_excel(x,sheet_name=f'{b} 방식1~3')
    A[A['방식'].isin(['방식 1, 2 기준','방식 3 기준'])][c].round(4).to_excel(x,sheet_name='보정 없음 기준',index=False)
    S[['모델']+c].round(4).to_excel(x,sheet_name='모델별',index=False)
T=A[A['시험']!='비난방 30벽'][c]; T.round(5).to_csv('/home/user/seoyoon/시정수_보정_정리/결과_논문그림/자료/그림5_외기어긋남_5모델평균.csv',index=False)
a=pd.read_pickle(O+'an12.pkl'); a=a[a['구간']=='난방 직후']; a.round(5).to_csv('/home/user/seoyoon/시정수_보정_정리/결과_논문그림/자료/그림4_난방직후_예측.csv',index=False)
