"""시험: 실측 실내 표면온도 Tsi(30분 평탄화)를 실내 경계로 직접 넣으면 열류가 더 잘 맞는가. 결과: 오히려 나빠짐(606 RMSE 0.83)."""
import sys; sys.path.insert(0,'/home/user/seoyoon/hfm_correction/src')
import wall1d as w, calibrate_full as cf, numpy as np, pandas as pd
from calibrate_cap import layers, parabola
from multiprocessing import Pool
LAMS=np.round(np.arange(0.05,0.1201,0.005),4); BIG=1e4
def run(args):
    u,lam=args; d,m=cf.data(u); qm=d.q.values
    Ts=pd.Series(d.Tsi.values).rolling(30,center=True,min_periods=1).mean().values
    To=pd.Series(d.To.values).rolling(30,center=True,min_periods=1).mean().values
    L=layers(1.0,lam); z=np.zeros(len(qm))
    b=w.simulate(L,Ts,To,hci=BIG,Tri=Ts,eps_i=0.0); q0=b['q_in']
    tau,V=w.modes(L,BIG,b['ho_tot'].mean()); hrb=b['hro'].mean()/0.9
    M=np.column_stack([w.simulate(L,z,z,hci=BIG,eps_i=0.0,rad='linear',hrb=hrb,T_init=V[:,j])['q_in'] for j in (0,1)])
    a=np.linalg.lstsq(M[m],(qm-q0)[m],rcond=None)[0]; q=q0+M@a
    return u,lam,np.sqrt(np.mean((q-qm)[m]**2)),q
if __name__=='__main__':
    with Pool(4) as p: R=p.map(run,[(u,l) for u in ['606','607','501'] for l in LAMS])
    out={}
    for u in ['606','607','501']:
        rs=[r for r in R if r[0]==u]; rm=np.array([r[2] for r in rs]); lam,rr,e=parabola(LAMS,rm)
        k=int(np.argmin(rm)); out[u]=rs[k][3]
        d,m=cf.data(u); q=rs[k][3]; rh=pd.Series(np.where(m,q-d.q.values,np.nan)).rolling(60,center=True,min_periods=30).mean()
        # surface-to-surface R and U with standard surface resistances
        Lw=layers(1.0,lam); Rw=sum(l[0]/l[1] for l in Lw) if isinstance(Lw[0],(tuple,list)) else None
        print(u,'λ',round(lam,4),'끝' if e else '','RMSE',round(rr,3),'1시간',round(np.nanstd(rh),3))
    np.savez_compressed('results/events/tsi_bc.npz',**out)
