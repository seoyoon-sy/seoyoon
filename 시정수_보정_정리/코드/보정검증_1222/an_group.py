"""시정수 대표값 하나의 영향(대표값하나_영향_PREREG.txt)."""
import sys; sys.argv=['x']
from common import *
B,T=pd.read_pickle(O+'vnew.pkl'); TO=pd.read_pickle(O+'tau_steps.pkl')['best']
def job(n):
    M=load(n); r=[]
    for s in TRAIN:
        c=VD['nh'][s]; g='다른 벽' if T[s]>=33 else '22 h 근처'
        for m,p in (('외기만',M[('H',s)].predict(feat(c,RT[s],'H',0,22))),('공통값',M[('H',s)].predict(feat(c,RT[s],'H',0.8390174700163557,22))),('자기 값',M[('H',s)].predict(feat(c,RT[s],'H',B[s],T[s])))): r+=[('실내',n,g,m,s,k+1,PSI[s],v) for k,v in enumerate(p)]
        c=VD['normal'][s]; g='다른 벽' if TO[s]>26 else '22 h 근처'
        for m,p in (('보정 없음',M[('A',s)].predict(feat(c,RT[s],'A'))),('공통값',M[('H',s)].predict(feat(c,RT[s],'H',0,22))),('자기 값',M[('H',s)].predict(feat(c,RT[s],'H',0,22,Eo=emaf(c['Tout'],TO[s])[I])))): r+=[('외기',n,g,m,s,k+1,PSI[s],v) for k,v in enumerate(p)]
    return pd.DataFrame(r,columns=['종류','모델','무리','방법','벽','밤','정답','예측'])
if __name__=='__main__':
    import multiprocessing as mp
    with mp.Pool(4) as p: D=pd.concat(p.map(job,MOD,chunksize=1))
    D.to_pickle(O+'an_group.pkl'); f=lambda g:pd.Series(met(g['정답'],g['예측']))
    print('실내 다른 벽',[(s[-24:],T[s],round(B[s],2),PSI[s]) for s in TRAIN if T[s]>=33]); print('외기 다른 벽',[(s[-24:],TO[s],PSI[s]) for s in TRAIN if TO[s]>26])
    R=[]
    for lab,d in (('실내: 난방을 켠 밤',D[(D['종류']=='실내')&(D['밤']==3)]),('실내: 30일 전체',D[D['종류']=='실내']),('외기: 1월 30일',D[D['종류']=='외기'])):
        x=d.groupby(['무리','모델','방법'],sort=False).apply(f,include_groups=False); x.insert(0,'시험',lab); R.append(x.reset_index()); print(lab); print(x[['R2','RMSE','평균차이']].unstack('방법').round(3).to_string())
    pd.concat(R).to_pickle(O+'an_group_tab.pkl')
