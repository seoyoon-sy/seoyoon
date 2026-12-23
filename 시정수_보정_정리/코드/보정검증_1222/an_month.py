"""측정용_학습범위_PREREG.txt: 1월 밤을 맞힐 때 학습 1월만 / 1월+2월 / 2월만. 두 달 모두 3D 모사기."""
import sys; sys.argv=['x']
from an_loco2 import *
WF=[sorted(TRAIN)[k::5] for k in range(5)]; BL=np.array_split(np.arange(30),6); TR=('1월만','1월+2월','2월만'); ME2=('보정 없음','외기 이력')
def job2(a):
    n,m,tr,W=a; Z={s:z_(s,m) for s in TRAIN}; T_=[x for x in TRAIN if x not in W]; rows=[]
    for B in ([np.arange(30)] if tr=='2월만' else BL):
        jan=np.setdiff1d(np.arange(30),np.arange(B[0]-2,B[-1]+3)); k={'1월만':jan,'1월+2월':np.r_[jan,np.arange(30,57)],'2월만':np.arange(30,57)}[tr]; assert not set(k)&set(B)
        g=MODELS[n]().fit(np.vstack([Z[x][k] for x in T_]),np.concatenate([np.full(len(k),PSI[x]) for x in T_]))
        for s in W: rows+=[(tr,m,n,t,s,PSI[s],v) for t,v in zip(B,g.predict(Z[s][B]))]
    return pd.DataFrame(rows,columns=['학습','방법','모델','밤','벽','정답','예측'])
if __name__=='__main__':
    with mp.Pool(4) as p: D=pd.concat(p.map(job2,[(n,m,tr,W) for n in ('ANN','RF','SVR','KNN3','2차다항') for tr in ('1월+2월','1월만','2월만') for m in ME2 for W in WF],chunksize=1))
    assert D.groupby(['학습','방법','모델']).size().eq(900).all(); M=D.groupby(['방법','모델','학습'],sort=False).apply(lambda g:pd.Series(met(g['정답'],g['예측'])),include_groups=False)
    print(M[['R2','RMSE','평균차이']].unstack('학습').round(3).to_string()); U=M['RMSE'].unstack('학습')
    print('1월+2월 < 1월만',(U['1월+2월']<U['1월만']).groupby(level=0,sort=False).sum().to_dict(),'| 1월+2월 < 2월만',(U['1월+2월']<U['2월만']).groupby(level=0,sort=False).sum().to_dict())
    M.round(4).reset_index().to_excel('/home/user/seoyoon/시정수_보정_정리/결과_외기조건/측정용_학습범위_결과.xlsx',index=False)
    # 태양 고도와 하루 길이 (기하 계산, 위도 37.48)
    for l,nd in (('12/17',351),('1/15',15),('2/15',46)):
        dc=np.radians(23.45*np.sin(np.radians(360*(284+nd)/365))); p=np.radians(37.48); print(l,'정오 고도',round(90-37.48+np.degrees(dc),1),'낮 길이 h',round(2/15*np.degrees(np.arccos(-np.tan(p)*np.tan(dc))),1))
