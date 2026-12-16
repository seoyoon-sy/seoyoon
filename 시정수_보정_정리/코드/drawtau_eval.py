"""도면 τ 시험 평가. 사전 기준: drawtau_PREREG.txt"""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf, pick
from sklearn.metrics import r2_score
from sklearn.ensemble import ExtraTreesRegressor
import gen
from hbcalc.presets import TRY3_MATERIALS as MAT
win='14h'; I=idx(win); H1=pd.read_pickle(G+'emu_hc.pkl'); H2=pd.read_pickle(G+'emu_hc2.pkl')
TE=[s for s in TEST if (s,20) in EM]; TX=np.arange(4,402,2)
VARS=['x1','all0.5','all2','all4','conc0.5','conc2','inner0.5','inner2']
def D(s,v):
    if v=='x1': return EM[(s,20)]
    if v.startswith('all'): return H1[(s,float(v[3:]) if v[3:]=='0.5' else int(v[3:]))]
    return H2[(s,v)]
def pickq(c,useTp):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; y=(c['Tin']-c['Tp']) if useTp else (c['Tp']-c['T'][:,r]); b=None
    for t in TX:
        q=(y*dT/(c['Tin']-emaf(c['Tout'],t)))[I].mean(1)/dT[I].mean(1); cv=q.std()/q.mean()
        if b is None or cv<b[1]: b=(t,cv)
    return int(b[0])
# 보정계수: 학습 벽(VOLTRA 20 ℃)에서만
TWd=[pick(VD['normal'][s],win) for s in TRAIN]; assert np.median(TWd)==22
T1=[pickq(VD['normal'][s],True) for s in TRAIN]; CAL=22/np.median(T1); print('학습 τ_1D 중앙',np.median(T1),'범위',min(T1),max(T1),'보정계수 c',round(CAL,4),flush=True)
LAY=[('concrete',200),('EPS',180),('0.5B cement block',90),('gypsum',10)]
def Ctot(v):
    f={m:1.0 for m,_ in LAY}
    if v.startswith('all'): f={m:float(v[3:]) for m in f}
    elif v.startswith('conc'): f['concrete']=float(v[4:])
    elif v.startswith('inner'): f['0.5B cement block']=f['gypsum']=float(v[5:])
    return sum(MAT[m].rho*f[m]*MAT[m].cp*d/1000 for m,d in LAY)
C0=Ctot('x1')
TR=[]
for v in VARS:
    for s in TRAIN+TE:
        c=D(s,v); TR.append((v,s,'학습' if s in TRAIN else '독립',pickq(c,False),CAL*pickq(c,True),22*Ctot(v)/C0))
TR=pd.DataFrame(TR,columns=['변형','벽','구분','τ_데이터','τ_도면','τ_C'])
TR['|ln(도면/데이터)|']=np.abs(np.log(TR.τ_도면/TR.τ_데이터)); TR['|ln(C/데이터)|']=np.abs(np.log(TR.τ_C/TR.τ_데이터))
S=TR.groupby('변형',sort=False).agg(τ_데이터=('τ_데이터','median'),τ_도면=('τ_도면','median'),τ_C=('τ_C','median'),도면오차중앙=('|ln(도면/데이터)|','median'),C오차중앙=('|ln(C/데이터)|','median'))
S['도면_판단A']=np.where(S.도면오차중앙<=np.log(1.25),'통과','실패'); S['C_판단A']=np.where(S.C오차중앙<=np.log(1.25),'통과','실패')
print(S.round(3).to_string(),flush=True)
TD={(r.변형,r.벽):r for r in TR.itertuples()}
def F(c,t):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=(c['Tp']-c['T'][:,r])*dT/(c['Tin']-emaf(c['Tout'],t)); return np.c_[dT[I].mean(1),dTs[I].mean(1)]
MM=dict(MODELS); MM['ET']=lambda: ExtraTreesRegressor(300,random_state=0,n_jobs=1)
SET={'τ 22 h':lambda v,s:22,'τ 도면':lambda v,s:TD[(v,s)].τ_도면,'τ_C (열용량비)':lambda v,s:TD[(v,s)].τ_C,'τ 데이터(상한)':lambda v,s:TD[(v,s)].τ_데이터}
rows=[]
for mname in ['2차다항','RF','KNN3','ET','ANN','SVR']:
    FN={s:F(VD['normal'][s],22) for s in TRAIN}
    ML={s:MM[mname]().fit(np.vstack([FN[x] for x in TRAIN if x!=s]),np.repeat([PSI[x] for x in TRAIN if x!=s],30)) for s in TRAIN}
    MA=MM[mname]().fit(np.vstack([FN[x] for x in TRAIN]),np.repeat([PSI[x] for x in TRAIN],30))
    for sn,fn in SET.items():
        for v in VARS:
            for g,W,mod in [('학습벽 LOCO',TRAIN,lambda s:ML[s]),('독립 9벽',TE,lambda s:MA)]:
                y=[];p=[]
                for s in W: q=mod(s).predict(F(D(s,v),fn(v,s))); y+=[PSI[s]]*30; p+=list(q)
                y=np.array(y);p=np.array(p); rows.append((mname,sn,g,v,r2_score(y,p),np.mean(p-y),np.mean(np.abs(p-y))))
    print(mname,flush=True)
R=pd.DataFrame(rows,columns=['모델','τ','검증','변형','R2','평균치우침','평균절대오차']); R.to_pickle(G+'drawtau_eval.pkl'); TR.to_pickle(G+'drawtau_tau.pkl'); S.to_pickle(G+'drawtau_S.pkl')
for g in ['학습벽 LOCO','독립 9벽']:
    print('==',g); print(R[R.검증==g].pivot_table(index=['τ','모델'],columns='변형',values='R2',sort=False).round(3).to_string())
x1=R[R.변형=='x1'].set_index(['모델','τ','검증']).R2
R['x1대비하락']=R.apply(lambda r: x1[(r.모델,r.τ,r.검증)]-r.R2,axis=1); R['판단B']=np.where(R['x1대비하락']<=0.05,'통과','실패')
R.to_pickle(G+'drawtau_eval.pkl')
print(R[(R.검증=='학습벽 LOCO')&(R.τ=='τ 도면')].pivot_table(index='모델',columns='변형',values='판단B',aggfunc='first',sort=False).to_string())
