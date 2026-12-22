"""계단 시험에서 일사나 실외 대류계수를 1월 값 그대로 두면 β가 어떻게 되는지 (벽 2개, 3D 모사기)."""
import os; os.environ['HB_VARIANT']='3d'
import sys; sys.argv=['x']; G='/tmp/claude-0/s/676462878000/scratchpad/g/'; sys.path[:0]=[G+'bchk',G+'../emu/examples',G]
import gen, numpy as np, pandas as pd, multiprocessing as mp
from hbcalc import Boundary, Solver
from hbcalc.validate import SIM_POS_VOLTRA_ORDER
V=gen.V; S=G+'step/'; D=gen.D
C={'모두 바꿈':(D+'Wall_HI.FHT',S+'HOc.FHT',S+'G0.FSG',S+'D0.FSD'),'실외 대류계수만 1월 그대로':(D+'Wall_HI.FHT',D+'Wall_HO.FHT',S+'G0.FSG',S+'D0.FSD'),'일사와 실외 대류계수 1월 그대로':(D+'Wall_HI.FHT',D+'Wall_HO.FHT',D+'Wall_IG2.FSG',D+'Wall_ID2.FSD')}
W=['단열재 조정 0.01+결로 방지 단열재 7.4']
def job(a):
    s,c=a; hi,ho,g,d=C[c]; fs=(S+'TO0.FTE',S+'TIstep10.FTE',ho,hi,g,d); m,pm=gen.wall(s); q=V.solver(m); q.run(V.bc(*fs,solar_shift_h=0.0)); T=np.array([q.series(f'surf_{p}')[:744] for p in SIM_POS_VOLTRA_ORDER]).T
    sp=Solver(pm); sp.run(Boundary.from_voltra_files(*fs,solar_shift_h=0.0),nsteps=744); return s,c,dict(T=T,Tp=sp.series('surf')[:744].copy(),Tin=np.asarray(q.bc.T_in)[:744].copy(),Tout=np.asarray(q.bc.T_out)[:744].copy())
if __name__=='__main__':
    with mp.Pool(3) as p: OUT=p.map(job,[(s,c) for s in W for c in C],chunksize=1)
    pd.to_pickle(OUT,G+'bchk/step_keep.pkl')
    from common import *; from an12 import fitb
    for s,c,v in OUT: t,b,r2=fitb(v,RT[s]); print(s,'|',c,'| β',round(b,3),'τ_i',t,'R²',round(r2,3),'| 600 h 이후 일반벽 흔들림',round(np.ptp(v['Tp'][600:]),3))
