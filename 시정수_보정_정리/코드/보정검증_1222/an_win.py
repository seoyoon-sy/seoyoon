"""2월_원인_시간구간_PREREG.txt. 2월은 시험에만 쓴다."""
import os; os.environ['HB_VARIANT']='3d'
import sys; G='/tmp/claude-0/s/676462878000/scratchpad/g/'; sys.path.insert(0,G+'../emu/examples')
from common import *
import gen, multiprocessing as mp
from hbcalc import Boundary
E9=pd.read_pickle(O+'emu3d_sunfix.pkl'); FB=pd.read_pickle(O+'emu3d_feb.pkl'); NS=pd.read_pickle(O+'emu3d_nosun.pkl'); P=O+'feb/'; J=I[:27]
WN={'18~07시 (14 h)':slice(0,14),'19~06시 (12 h)':slice(1,13),'21~06시 (10 h)':slice(3,13),'00~06시 (7 h)':slice(6,13),'03~06시 (4 h)':slice(9,13)}
b=Boundary.from_voltra_files(*[P+f'fix_{i}.{t}' for i,t in enumerate(('FTE','FTE','FHT','FHT','FSG','FSD'))],solar_shift_h=0.0,day0=1); To=np.asarray(b.T_out)[:1416]; IR=b.irradiance()[:1416]; EO=emaf(To,TAU); ES=emaf(To+0.9*IR/np.asarray(b.h_out)[:1416],TAU)
JF=lambda s,src: {'Tin':np.full(1416,20.0),'Tout':To,'Tp':np.r_[src[s]['Tp'],FB[(s,'rule')]['Tp']] if (s,'rule') in FB else None,'T':np.vstack([src[s]['T'],FB[(s,'rule')]['T']])}
def X(c,r,II,w,m):
    h=II[:,w]; dT=(c['Tin']-c['Tout'])[h]; q=(c['Tp']-c['T'][:,r])[h]
    if m!='보정 없음': q=q*dT/(c['Tin'][h]-(EO if m=='외기 이력' else ES)[h])
    return np.c_[dT.mean(1),q.mean(1)]
def one(n):
    out=[]
    for d in ('지금 일사','바로잡은 일사'):
        C={s:(E9[s] if d=='바로잡은 일사' else JF(s,VD['normal' if s in TRAIN else 'test'])) for s in TRAIN+TE9}
        for wn,w in WN.items():
            for m in ('보정 없음','외기 이력')+(('일사 넣은 이력',) if d=='바로잡은 일사' else ()):
                Z={s:X(C[s],RT[s],I,w,m) for s in TRAIN}; fit=lambda tr:MODELS[n]().fit(np.vstack([Z[x] for x in tr]),np.concatenate([np.full(30,PSI[x]) for x in tr]))
                M=[('독립 9벽',fit(TRAIN),TE9)]+([('학습 30벽 (벽 하나 빼기)',fit([x for x in TRAIN if x!=s]),[s]) for s in TRAIN] if n=='2차다항' else [])
                for lab,f,S in M:
                    for s in S:
                        r=RT[s] if s in TRAIN else RX[s]
                        for mo,II in (('1월',I),('2월',744+J)): out+=[(d,wn,m,lab,n,mo,s,PSI[s],p) for p in f.predict(X(C[s],r,II,w,m))]
    return pd.DataFrame(out,columns=['일사','구간','방법','시험','모델','달','벽','정답','예측'])
if __name__=='__main__':
    print('확인: 2월 외기 두 자료 같은가',np.abs(To[744:]-FB[(TRAIN[0],'rule')]['Tout']).max())
    with mp.Pool(4) as p: D=pd.concat(p.map(one,['RF','ANN','SVR','KNN3','2차다항'],chunksize=1))
    M=D.groupby(['일사','구간','방법','시험','모델','달'],sort=False).apply(lambda g:pd.Series(met(g['정답'],g['예측'])),include_groups=False).unstack('달'); T=pd.DataFrame({'1월 R2':M[('R2','1월')],'1월 RMSE':M[('RMSE','1월')],'2월 R2':M[('R2','2월')],'2월 RMSE':M[('RMSE','2월')],'2월 평균차이':M[('평균차이','2월')]}); T['통과']=(T['2월 R2']>=T['1월 R2']-0.05)&(T['2월 평균차이'].abs()<=0.02)
    A=T.xs('독립 9벽',level='시험'); print(A.groupby(level=[0,1,2],sort=False)[['1월 R2','1월 RMSE','2월 R2','2월 RMSE','2월 평균차이']].mean().round(3).to_string()); print(T.xs('2차다항',level='모델').round(3).to_string()); print('통과한 경우',T[T['통과']].round(3).to_string())
    g=A['2월 R2'].groupby(level=[0,1,2]).mean(); print('판정 구간',{d:round(g[(d,'19~06시 (12 h)','외기 이력')]-g[(d,'18~07시 (14 h)','외기 이력')],3) for d in ('지금 일사','바로잡은 일사')})
    H=[]; hr=[(18+k)%24 for k in range(14)]
    for s,c in NS.items():
        q0=c['Tp']-c['T'][:,RT[s]]; q1=E9[s]['Tp']-E9[s]['T'][:,RT[s]]
        for mo,II in (('1월',I[3:]),('2월',744+J)): H.append(pd.DataFrame({'벽':s,'달':mo,'시각':hr,'감소 %':100*(1-q1[II].mean(0)/q0[II].mean(0)),'감소 ℃':(q0-q1)[II].mean(0),'일사 0 ΔTs':q0[II].mean(0)}))
    H=pd.concat(H); print(H.groupby(['달','시각'],sort=False)[['감소 %','감소 ℃','일사 0 ΔTs']].mean().unstack(0).round(3).to_string())
    pd.to_pickle(dict(T=T,H=H),O+'an_win.pkl')
