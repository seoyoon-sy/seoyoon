"""2월_주신자료그대로_PREREG.txt [추가]: 엑셀 자료 그대로, 1월과 2월 모두 모사기, 한 벽체씩 빼기."""
import sys; sys.argv=['x']
from an_asis import *
EM=pd.read_pickle(G+'emu3d_all.pkl'); ME=('보정 없음','외기 이력','K2')
def z_(s,m):
    a,b2=EM[(s,20)],FB[(s,'rule')]; q=np.r_[a['Tp']-a['T'][:,RT[s]],b2['Tp']-b2['T'][:,RT[s]]][II]; dT=(20-T0)[II]; assert np.ptp(a['Tin'])==0 and np.abs(a['Tout']-T0[:744]).max()==0
    return np.c_[dT.mean(1),(q if EE[m] is None else q*dT/(20-EE[m][II])).mean(1)]
def job(a):
    n,m,tr=a; Z={s:z_(s,m) for s in TRAIN}; k=np.arange(57 if tr=='1월+2월' else 30); rows=[]
    for s in TRAIN:
        T_=[x for x in TRAIN if x!=s]; g=MODELS[n]().fit(np.vstack([Z[x][k] for x in T_]),np.concatenate([np.full(len(k),PSI[x]) for x in T_])); rows+=[(tr,m,n,'1월' if t<30 else '2월',t,s,PSI[s],v) for t,v in enumerate(g.predict(Z[s]))]
    return pd.DataFrame(rows,columns=['학습','방법','모델','달','밤','벽','정답','예측'])
if __name__=='__main__':
    with mp.Pool(4) as p: D=pd.concat(p.map(job,[(n,m,tr) for n in ('ANN','RF','SVR','KNN3','2차다항') for tr in ('1월+2월','1월만') for m in ME],chunksize=1))
    assert D.groupby(['학습','방법','모델']).size().eq(30*57).all(); M=pd.concat([D,D.assign(달='두 달')]).groupby(['학습','달','방법','모델'],sort=False).apply(lambda g:pd.Series(met(g['정답'],g['예측'])),include_groups=False); print(M[['R2','RMSE','평균차이']].unstack('방법').round(3).to_string())
    with pd.ExcelWriter('/home/user/seoyoon/시정수_보정_정리/결과_외기조건/2월_주신자료그대로_결과.xlsx',engine='openpyxl',mode='a',if_sheet_exists='replace') as e: M.round(4).reset_index().to_excel(e,sheet_name='추가_벽체하나빼기_모사기',index=False)
