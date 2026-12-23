"""0.06+0.004 마지막 파일: 결로 방지 단열재 밀도, 비열을 바꿔 어느 값으로 계산됐는지 확인."""
import os; os.environ['HB_VARIANT']='3d'
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; sys.argv=['x']; G='/tmp/claude-0/s/676462878000/scratchpad/g/'; sys.path[:0]=[G+'bchk',G+'../emu/examples',G]
import gen, numpy as np, pandas as pd, multiprocessing as mp
from hbcalc.validate import SIM_POS_VOLTRA_ORDER
V=gen.V; S=G+'step/'; D=gen.D; s='단열재 조정 0.06+결로 방지 단열재 0.004'
def job(a):
    r,c=a; m,pm=gen.wall(s)
    if r: m=m.with_properties(rho={'XPS':r},cp={'XPS':c})
    q=V.solver(m); q.run(V.bc(S+'TO0.FTE',S+'TIstep10.FTE',S+'HOc.FHT',D+'Wall_HI.FHT',S+'G0.FSG',S+'D0.FSD',solar_shift_h=0.0)); return a,np.array([q.series(f'surf_{p}')[:744] for p in SIM_POS_VOLTRA_ORDER]).T
if __name__=='__main__':
    with mp.Pool(4) as p: OUT=p.map(job,[(0,0),(2200,1300),(2200,795),(25,795)],chunksize=1)
    pd.to_pickle(OUT,G+'bchk/vden2.pkl')
    from vread2 import vread744; from common import *; from an12 import fitb
    T0=vread744('/tmp/claude-0/s/676462878000/scratchpad/beta_new/TRY3_Plus_QTest2_0.06+0.004.txt')[1][:,7::2]; P=vread744('/tmp/claude-0/s/676462878000/scratchpad/beta_zip/x/TRY3_Plus_2D_0.06.txt')[1][:,5]; e={k[0]:v for k,v in pd.read_pickle(G+'step/step30_3d_10.pkl').items()}[s]
    for a,T in OUT: d=T0-T; t,b,r2=fitb(dict(Tin=e['Tin'],Tout=e['Tout'],Tp=P,T=T),RT[s]); print('밀도, 비열',a if a[0] else '1월과 같음(25, 1300)','| 받은 파일과 최대 차이',np.abs(d).max().round(3),'RMSE',np.sqrt((d**2).mean()).round(4),'| β',round(b,3),'τ_i',t)
