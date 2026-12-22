"""2월_주신자료그대로_PREREG.txt. 학습 1월 VOLTRA, 시험 2월 모사기(엑셀 자료 그대로)."""
import sys; sys.argv=['x']
from an_win import *
from gen_feb import JAN
bj=Boundary.from_voltra_files(*JAN,solar_shift_h=0.0,day0=1); bf=Boundary.from_voltra_files(*[P+f'rule_{i}.{t}' for i,t in enumerate(('FTE','FTE','FHT','FHT','FSG','FSD'))],solar_shift_h=0.0,day0=22)
cat=lambda f:np.r_[f(bj)[:744],f(bf)[240:912]]; T0=cat(lambda b:np.asarray(b.T_out)); HO=cat(lambda b:np.asarray(b.h_out)); I0=cat(lambda b:b.irradiance()); assert np.abs(T0-To).max()==0
sh9=lambda x:x[np.maximum(np.arange(1416)-9,0)]; EE={'보정 없음':None,'외기 이력':emaf(T0,TAU),'K1':emaf(sh9(T0+0.9*I0/(HO+4.725)),16.5),'K2':emaf(sh9(T0+0.9*I0/(16.032+4.725)),16.5)}
C={s:JF(s,VD['normal' if s in TRAIN else 'test']) for s in TRAIN+TE9}; II=np.vstack([I,744+J])
def Z(s,m):
    c=C[s]; r=RT[s] if s in TRAIN else RX[s]; dT=(20-T0)[II]; q=(c['Tp']-c['T'][:,r])[II]; q=q if EE[m] is None else q*dT/(20-EE[m][II]); return np.c_[dT.mean(1),q.mean(1)]
def one5(a):
    n,m=a; z={s:Z(s,m) for s in TRAIN+TE9}; rows=[]; fit=lambda tr:MODELS[n]().fit(np.vstack([z[x][:30] for x in tr]),np.concatenate([np.full(30,PSI[x]) for x in tr]))
    for lab,g,S in [('독립 9벽',fit(TRAIN),TE9)]+[('벽체 하나 빼기 30벽',fit([x for x in TRAIN if x!=s]),[s]) for s in TRAIN]:
        for s in S: rows+=[(lab,m,n,'1월' if i<30 else '2월',i,s,PSI[s],v) for i,v in enumerate(g.predict(z[s]))]
    return pd.DataFrame(rows,columns=['시험','방법','모델','달','밤','벽','정답','예측'])
if __name__=='__main__':
    print('동쪽 벽 일사 kWh/m2 하루 1월',(I0[:744].sum()/31e3).round(2),'2월',(I0[744:].sum()/28e3).round(2),'최대',I0[:744].max().round(0),I0[744:].max().round(0),'| h_o 1월',HO[:744].min().round(1),HO[:744].max().round(1),'2월',HO[744:].min().round(1),HO[744:].max().round(1),'| 분모 최소 2월',{k:(20-e)[II[30:]].min().round(1) for k,e in EE.items() if e is not None})
    with mp.Pool(4) as p: D=pd.concat(p.map(one5,[(n,m) for n in ('RF','ANN','SVR','KNN3','2차다항') for m in EE],chunksize=1))
    M=D.groupby(['시험','방법','모델','달'],sort=False).apply(lambda g:pd.Series(met(g['정답'],g['예측'])),include_groups=False).unstack('달'); T=pd.DataFrame({k+' '+q:M[(q,k)] for k in ('1월','2월') for q in ('R2','RMSE','평균차이')}); T['통과']=(T['2월 R2']>=T['1월 R2']-0.05)&(T['2월 평균차이'].abs()<=0.02); print(T.round(3).to_string())
    old=pd.read_pickle(O+'an_feb.pkl')['C']; print('앞서 계산한 값과의 최대 차이 (독립, 외기 이력/보정 없음)',max(abs(T.loc[('독립 9벽',m,n),'2월 R2']-old.loc[('독립 9벽',m,n),'2월 R2']) for m in ('보정 없음','외기 이력') for n in MOD))
    d=(20-T0)[II].mean(1); k=(d>=18)&(d<=24); sun=np.array([I0[h[0]-18:h[0]].sum()/1000 for h in II]); a=k&(np.arange(57)<30)&(np.arange(57)>0); b2=k&(np.arange(57)>=30); W=[]
    for lab,x in (('1월',a),('2월',b2)): W.append((lab,int(x.sum()),d[x].mean(),sun[x].mean())+tuple(np.mean([Z(s,m)[x,1].mean() for s in TRAIN+TE9]) for m in EE))
    W=pd.DataFrame(W,columns=['달','밤 수','평균 온도차','그날 낮 동쪽 벽 일사 kWh/m2']+['표면온도차 '+m for m in EE]); print(W.round(3).to_string()); w1='결로 방지 단열재 1.6'; print(w1,PSI[w1],[(lab,{m:Z(w1,m)[x,1].mean().round(2) for m in EE}) for lab,x in (('1월',a),('2월',b2))]); pd.to_pickle(dict(T=T,W=W),O+'an_asis.pkl')
    with pd.ExcelWriter('/home/user/seoyoon/시정수_보정_정리/결과_외기조건/2월_주신자료그대로_결과.xlsx') as e: pd.DataFrame({'설명':['2월_주신자료그대로_PREREG.txt 결과. 기상 자료는 엑셀 그대로. 학습 1월 VOLTRA, 시험 2월 3D 모사기. RMSE와 평균차이(예측 Ψ − 정답 Ψ) 단위 W/(m·K).','K1: 기온+일사, 지연 9 h, τ 16.5 h, 시간별 실외 대류계수 + 복사 4.725. K2: 대류계수 16.032 일정.']}).to_excel(e,sheet_name='설명',index=False); T.round(4).reset_index().to_excel(e,sheet_name='모델별',index=False); W.round(4).to_excel(e,sheet_name='온도차_같은_밤_비교',index=False)
