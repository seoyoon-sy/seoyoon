import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf, TAUS
win='14h'; I=idx(win)
def pick(c,r,nights):
    dT=c['Tin']-c['Tout']; dTs=c['Tp']-c['T'][:,r]; best=None
    for t in TAUS:
        q=(dTs*dT/(c['Tin']-emaf(c['Tout'],t)))[I][nights].mean(1)/dT[I][nights].mean(1); cv=q.std()/q.mean()
        if best is None or cv<best[1]: best=(t,cv)
    return best[0]
rows=[]
for grp,keys in [('학습30',[('normal',s) for s in TRAIN]),('독립10',[('test',s) for s in TEST])]:
    for k,s in keys:
        c=VD[k][s]; r=rep_of(c,win); t30=pick(c,r,np.arange(30))
        for N in [3,5,7,10,14,21]:
            ts=[pick(c,r,np.arange(a,a+N)) for a in range(0,30-N+1)]
            for t in ts: rows.append((grp,s,N,t30,t))
d=pd.DataFrame(rows,columns=['그룹','벽','밤수','τ30','τN']); d['비']=d.τN/d.τ30
print(d.groupby(['그룹','밤수']).apply(lambda x:pd.Series({'25%이내 비율':(abs(x.비-1)<=0.25).mean(),'비 중앙':x.비.median(),'비 p10':x.비.quantile(.1),'비 p90':x.비.quantile(.9),'끝값(4,120)':x.τN.isin([4,120]).mean()})).round(2).to_string())
print(d.groupby('그룹').τ30.describe())
import scipy.stats as st
t30=d.drop_duplicates('벽').set_index('벽').τ30
