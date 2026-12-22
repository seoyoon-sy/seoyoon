"""한 벽체씩 빼는 교차검증, S2(기온+일사, 지연 9 h, τ 16.5 h), 모델 5개."""
import sys; sys.argv=['x','x']
from an_solfix import *
KEY='S2 기온+일사, 지연 9 h + τ 16.5 h'
def job(a):
    n,tr,h=a; Z={s:F(E9[s],RT[s],E[KEY]) for s in TRAIN}; k=np.arange(30 if tr=='1월만' else 57); rows=[]
    for s in TRAIN[h::2]:
        T_=[x for x in TRAIN if x!=s]; m=MODELS[n]().fit(np.vstack([Z[x][k] for x in T_]),np.concatenate([np.full(len(k),PSI[x]) for x in T_])); rows+=[(tr,n,'1월' if t<30 else '2월',t,s,PSI[s],v) for t,v in enumerate(m.predict(Z[s]))]
    return pd.DataFrame(rows,columns=['학습','모델','달','밤','벽','정답','예측'])
if __name__=='__main__':
    J_=[(n,tr,h) for n in ('RF','ANN','SVR','KNN3','2차다항') for tr in ('1월+2월','1월만') for h in (0,1)]
    with mp.Pool(4) as p: D=pd.concat(p.map(job,J_,chunksize=1))
    assert D.groupby(['학습','모델']).size().eq(30*57).all(); D2=pd.concat([D,D.assign(달='두 달')]); M=D2.groupby(['학습','달','모델'],sort=False).apply(f,include_groups=False); print(M.round(3).to_string()); M.to_pickle(O+'an_loco.pkl')
    c=pd.read_pickle(O+'an_multi_cv.pkl'); print(c.loc['CV1'].drop('일사 넣은 이력',level=0).round(3).to_string())
    from openpyxl import load_workbook
    P='/home/user/seoyoon/시정수_보정_정리/결과_외기조건/바깥계단_지연_결과.xlsx'
    with pd.ExcelWriter(P,engine='openpyxl',mode='a',if_sheet_exists='replace') as e: M.round(4).reset_index().to_excel(e,sheet_name='추가2_벽체하나빼기',index=False)
