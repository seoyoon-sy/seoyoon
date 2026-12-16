"""열용량 시험 평가. 학습: VOLTRA 20 ℃ 30벽(τ 없음 / τ 22 h). 검증: 모사기 밀도 x0.5/x1/x2/x4. 사전 기준은 heatcap_PREREG.txt."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf, pick, TAUS
from sklearn.metrics import r2_score
from sklearn.ensemble import ExtraTreesRegressor
win='14h'; I=idx(win); H=pd.read_pickle(G+'emu_hc.pkl')
TW=[pick(VD['normal'][s],win) for s in TRAIN]; T0=float(np.median(TW)); assert T0==22
FS=[0.5,1,2,4]; TE=[s for s in TEST if (s,20) in EM]
def D(s,f): return EM[(s,20)] if f==1 else H[(s,f)]
TX=list(range(4,402,2))
def pickx(c):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]; b=None
    for t in TX:
        q=(dTs*dT/(c['Tin']-emaf(c['Tout'],t)))[I].mean(1)/dT[I].mean(1); cv=q.std()/q.mean()
        if b is None or cv<b[1]: b=(t,cv)
    return b[0]
# 1) 벽별 τ
TR=[]
for f in FS:
    for s in TRAIN+TE:
        c=D(s,f); TR.append((f,s,'학습' if s in TRAIN else '독립',pick(c,win),pickx(c)))
TR=pd.DataFrame(TR,columns=['밀도배','벽','구분','τ(4~120)','τ(4~400)'])
print(TR.groupby('밀도배').agg(중앙_120=('τ(4~120)','median'),경계120비율=('τ(4~120)',lambda x:(x==120).mean()),중앙_400=('τ(4~400)','median'),p25=('τ(4~400)',lambda x:np.percentile(x,25)),p75=('τ(4~400)',lambda x:np.percentile(x,75)),경계400비율=('τ(4~400)',lambda x:(x==400).mean())).round(3).to_string(),flush=True)
TWX={(r.밀도배,r.벽):r._5 for r in TR.itertuples()}
def F(c,t):
    r=rep_of(c,win); dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]
    if t: dTs=dTs*dT/(c['Tin']-emaf(c['Tout'],t))
    return np.c_[dT[I].mean(1),dTs[I].mean(1)]
MM=dict(MODELS); MM['ET']=lambda: ExtraTreesRegressor(300,random_state=0,n_jobs=1)
rows=[]
for mname in ['2차다항','RF','KNN3','ET','ANN','SVR']:
  for tl,ttr in [('τ 없음',None),('τ 22 h',T0),('τ 22 h 학습, 시험은 벽별 τ(상한)',T0)]:
    FN={s:F(VD['normal'][s],ttr) for s in TRAIN}
    def tf(s,f):
        if tl=='τ 없음': return F(D(s,f),None)
        if tl=='τ 22 h': return F(D(s,f),T0)
        return F(D(s,f),TWX[(f,s)])
    Y={(g,f):[[],[]] for g in ['학습벽 LOCO','독립 9벽'] for f in FS}
    for s in TRAIN:
        tr=[x for x in TRAIN if x!=s]; m=MM[mname]().fit(np.vstack([FN[x] for x in tr]),np.repeat([PSI[x] for x in tr],30))
        for f in FS: p=m.predict(tf(s,f)); Y[('학습벽 LOCO',f)][0]+=[PSI[s]]*30; Y[('학습벽 LOCO',f)][1]+=list(p)
    m=MM[mname]().fit(np.vstack([FN[x] for x in TRAIN]),np.repeat([PSI[x] for x in TRAIN],30))
    for s in TE:
        for f in FS: p=m.predict(tf(s,f)); Y[('독립 9벽',f)][0]+=[PSI[s]]*30; Y[('독립 9벽',f)][1]+=list(p)
    for (g,f),(y,p) in Y.items():
        y=np.array(y); p=np.array(p); rows.append((mname,tl,g,f,r2_score(y,p),np.mean(p-y),np.mean(np.abs(p-y))))
  print(mname,flush=True)
R=pd.DataFrame(rows,columns=['모델','τ','검증','밀도배','R2','평균치우침','평균절대오차']); R.to_pickle(G+'hc_eval.pkl'); TR.to_pickle(G+'hc_tau.pkl')
for g in ['학습벽 LOCO','독립 9벽']:
    print('==',g); print(R[R.검증==g].pivot_table(index=['τ','모델'],columns='밀도배',values='R2',sort=False).round(3).to_string())
    print(R[R.검증==g].pivot_table(index=['τ','모델'],columns='밀도배',values='평균치우침',sort=False).round(4).to_string())
