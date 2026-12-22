import sys; sys.argv=['x','x']
from an_solfix import *
from openpyxl import load_workbook
P='/home/user/seoyoon/시정수_보정_정리/결과_외기조건/'; a=pd.read_pickle(O+'an_solfix_main.pkl'); u=pd.read_pickle(O+'an_solfix_multi.pkl')['M']; rows=[]
for p in ('S1 기온+일사, τ 22 h','S2 기온+일사, 지연 9 h + τ 16.5 h'):
    Z={s:F(E9[s],RT[s] if s in TRAIN else RX[s],E[p]) for s in TRAIN+TE9}
    for n in MOD:
        t,v=[],[]
        for B in np.array_split(np.arange(30),3):
            k=np.setdiff1d(np.arange(30),B); m=MODELS[n]().fit(np.vstack([Z[s][k] for s in TRAIN]),np.concatenate([np.full(len(k),PSI[s]) for s in TRAIN]))
            for s in TE9: t+=[PSI[s]]*len(B); v+=list(m.predict(Z[s][B]))
        r=met(np.array(t),np.array(v)); q=u.loc[(p,n,'2월')]; rows.append((p,n,r['R2'],r['RMSE'],q['R2'],q['RMSE'],q['평균차이'],bool(q['R2']>=r['R2']-.05 and abs(q['평균차이'])<=.02)))
V=pd.DataFrame(rows,columns=['이력','모델','비교 1월 새 밤 R2','비교 RMSE','1+2월 학습 2월 새 밤 R2','RMSE','평균차이','통과']); print(V.round(3).to_string()); print(V.groupby('이력').mean(numeric_only=True).round(3).to_string())
with pd.ExcelWriter(P+'바깥계단_지연_결과.xlsx',engine='openpyxl',mode='a',if_sheet_exists='replace') as e:
    pd.DataFrame({'설명':['[추가]의 결과. 앞 시트(모델평균, 모델별_판정, 온도차_범위별, 벽체별_비율)의 P2, P3은 일사 항에 바깥 복사를 빠뜨린 잘못된 식의 결과이다. 기록으로 남긴다.','고친 식: 0.9·I/(16.032+4.725). S로 시작하는 줄이 고친 결과이다.','독립 9벽에서 기준을 통과한 모델은 없다(1월만 학습). 2월을 여러 번 본 뒤의 계산이므로 보지 않은 날씨로 확인이 필요하다.']}).to_excel(e,sheet_name='추가_설명',index=False)
    t=a['T'].reset_index(); t.groupby(['시험','이력'],sort=False)[['1월 R2','1월 RMSE','2월 R2','2월 RMSE','2월 평균차이']].mean().round(4).reset_index().to_excel(e,sheet_name='추가_모델평균',index=False); t.round(4).to_excel(e,sheet_name='추가_모델별_판정',index=False); a['Q'].reset_index().round(4).to_excel(e,sheet_name='추가_온도차_범위별',index=False); a['C'].round(4).to_excel(e,sheet_name='추가_벽체별_비율',index=False); u.round(4).reset_index().to_excel(e,sheet_name='추가_1월2월_학습',index=False); V.round(4).to_excel(e,sheet_name='추가_1월2월_판정',index=False)
for n in ('외기조건_2월_모사기_결과','2월_일사시각수정_결과','2월_원인_시간구간_결과','2월_원인_온도차와일사_결과','여러달_학습_결과'):
    q=P+n+'.xlsx'
    if not os.path.exists(q): print('없음',n); continue
    w_=load_workbook(q); s=w_.create_sheet('정정_2026-12-22',0); s['A1']='이 파일에서 일사를 넣은 결과(일사 넣은 이력, 상당외기온도)는 일사 항에 바깥 복사(4.725)를 빠뜨려 햇빛을 약 30 % 크게 넣은 값이다. 고친 결과는 바깥계단_지연_결과.xlsx의 "추가_" 시트를 본다. 일사를 넣지 않은 결과는 그대로 맞다.'; s.column_dimensions['A'].width=140; w_.save(q)
