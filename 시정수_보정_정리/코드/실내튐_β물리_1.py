import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
from zoo import *
from tauwall import emaf
O='/tmp/claude-0/s/676462878000/scratchpad/g/step/'
st=pd.read_pickle(O+'step30.pkl'); F=pd.read_pickle(O+'fit30.pkl')
import pickle
rows=[]
for (nm,_),c in st.items():
    r=rep_of(VD['normal'][nm],'14h'); dTs=c['Tp']-c['T'][:,r]; dT=c['Tin']-c['Tout']; q=dTs/dT
    qs=q[600:].mean(); q0=q[200:239].mean()
    # 계단 직후 표면온도 변화량 (차분): 계단 직전 대비
    Tp=c['Tp']; Tb=c['T'][:,r]; Ti=c['Tin']
    dTi=Ti[245]-Ti[235]
    jp=(Tp[240:244]-Tp[238]); jb=(Tb[240:244]-Tb[238])
    rows.append(dict(벽=nm,Ψ=VD['psi'][nm] if nm in VD['psi'] else np.nan,q_ss=qs,q_pre=q0,
        q1=q[241]/qs-1,q2=q[242]/qs-1,q3=q[243]/qs-1,qmax=q[241:300].max()/qs-1,
        Tp_jump1=(Tp[241]-Tp[239])/dTi,Tb_jump1=(Tb[241]-Tb[239])/dTi,
        Tp_ss=(Tp[700:].mean()-Tp[200:239].mean())/dTi,Tb_ss=(Tb[700:].mean()-Tb[200:239].mean())/dTi))
P=pd.DataFrame(rows).set_index('벽').join(F)
print(Ti[230:250])
pd.set_option('display.width',250)
print(P.round(3).to_string())
P.to_pickle(O+'phys.pkl')
