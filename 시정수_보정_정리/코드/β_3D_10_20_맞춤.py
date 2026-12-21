"""사전등록 2절: 학습 30벽 실내 계단 응답으로 β, τ_i 맞춤 (3D 모사기, 10 → 20 ℃)."""
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf
O='/tmp/claude-0/s/676462878000/scratchpad/g/step/'
st=pd.read_pickle(O+'step30_3d_10.pkl'); rows=[]
for (nm,_),c in st.items():
    r=rep_of(VD['normal'][nm],'14h'); dTs=c['Tp']-c['T'][:,r]; dT=c['Tin']-c['Tout']; q=dTs/dT; qs=q[600:].mean()
    y=q/qs-1; h=np.arange(241,441); best=None
    for ti in range(1,121):
        x=(c['Tin']-emaf(c['Tin'],ti))/dT; b=(x[h]@y[h])/(x[h]@x[h]); sse=((y[h]-b*x[h])**2).sum()
        if best is None or sse<best[0]: best=(sse,ti,b)
    sst=((y[h]-y[h].mean())**2).sum(); rows.append((nm,best[1],best[2],1-best[0]/sst))
F=pd.DataFrame(rows,columns=['벽','τ_i','β','맞춤 R2']).set_index('벽')
print(F.describe().round(3).to_string()); F.to_pickle(O+'fit30_3d_10.pkl')
print(F.sort_values('β').round(3).to_string())
