"""2월_벽별시정수_PREREG.txt."""
import sys; sys.argv=['x']
from an_asis import *
RR=pd.read_pickle(O+'an_ostep.pkl')['R'].set_index('벽'); SK=T0+0.9*I0/(16.032+4.725)
def Eo(s,m):
    r=RR.loc[s]
    if m=='A1': return emaf(T0,float(r['τ (지연 없음)']))
    d_=int(r['지연 d (h)']); return emaf(SK[np.maximum(np.arange(1416)-d_,0)],float(r['τ (h)']))
def Zo(s,m): c=C[s]; dT=(20-T0)[II]; q=(c['Tp']-c['T'][:,RT[s]])[II]; return np.c_[dT.mean(1),(q*dT/(20-Eo(s,m)[II])).mean(1)]
def job(a):
    n,m,h=a; z={s:Zo(s,m) for s in TRAIN}; rows=[]
    for s in TRAIN[h::2]:
        tr=[x for x in TRAIN if x!=s]; g=MODELS[n]().fit(np.vstack([z[x][:30] for x in tr]),np.concatenate([np.full(30,PSI[x]) for x in tr])); rows+=[(m,n,'1월' if i<30 else '2월',i,s,PSI[s],v) for i,v in enumerate(g.predict(z[s]))]
    return pd.DataFrame(rows,columns=['방법','모델','달','밤','벽','정답','예측'])
if __name__=='__main__':
    with mp.Pool(4) as p: D=pd.concat(p.map(job,[(n,m,h) for n in ('RF','ANN','SVR','KNN3','2차다항') for m in ('A1','B1') for h in (0,1)],chunksize=1))
    M=D.groupby(['방법','모델','달'],sort=False).apply(lambda g:pd.Series(met(g['정답'],g['예측'])),include_groups=False).unstack('달'); T=pd.DataFrame({k+' '+q:M[(q,k)] for k in ('1월','2월') for q in ('R2','RMSE','평균차이')})
    o=pd.read_pickle(O+'an_asis.pkl')['T'].loc['벽체 하나 빼기 30벽'].drop(columns='통과'); T=pd.concat([o.loc[['외기 이력']].rename(index={'외기 이력':'A0'}),T.loc[['A1']],o.loc[['K2']].rename(index={'K2':'B0'}),T.loc[['B1']]]); print(T.round(3).to_string()); A=T.groupby(level=0,sort=False).mean(); print(A.round(3).to_string())
    gap=A.loc['A0','1월 R2']-A.loc['A0','2월 R2']; print('1월과 2월 차이',round(gap,3),'A1-A0',round(A.loc['A1','2월 R2']-A.loc['A0','2월 R2'],3),'B0-A0',round(A.loc['B0','2월 R2']-A.loc['A0','2월 R2'],3),'B1-B0',round(A.loc['B1','2월 R2']-A.loc['B0','2월 R2'],3))
    with pd.ExcelWriter('/home/user/seoyoon/시정수_보정_정리/결과_외기조건/2월_벽별시정수_결과.xlsx') as e: pd.DataFrame({'설명':['2월_벽별시정수_PREREG.txt 결과. A0 외기 이력 22 h 공통, A1 외기 이력 벽별 τ, B0 햇빛 보정 공통, B1 햇빛 보정 벽별. RMSE와 평균차이 단위 W/(m·K). 벽별 값은 원인 확인용이며 현장에서 알 수 없다.']}).to_excel(e,sheet_name='설명',index=False); A.round(4).reset_index().to_excel(e,sheet_name='5모델평균',index=False); T.round(4).reset_index().to_excel(e,sheet_name='모델별',index=False); RR.round(3).reset_index().to_excel(e,sheet_name='벽별_시정수',index=False)
