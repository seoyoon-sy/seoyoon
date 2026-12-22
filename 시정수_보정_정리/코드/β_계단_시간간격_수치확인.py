"""수치 확인: 그림 3 벽(Ψ 0.748)의 10 -> 20 ℃ 계단을 시간 간격 10분으로 다시 계산(3D 모사기). 1시간 간격 Crank-Nicolson의 톱니가 수치 진동인지와 β 영향 확인."""
import os; os.environ['HB_VARIANT']='3d'
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[v]='1'
import sys; sys.argv=['x']; G='/tmp/claude-0/s/676462878000/scratchpad/g/'; sys.path.insert(0,G); sys.path.insert(0,G+'../emu/examples')
import gen, numpy as np, pandas as pd
from hbcalc import Boundary, Solver
from hbcalc.validate import SIM_POS_VOLTRA_ORDER
V=gen.V; S=G+'step/'; nm='단열재 조정 0.01+결로 방지 단열재 7.4'
fs=(S+'TO0.FTE',S+'TIstep10.FTE',S+'HOc.FHT',gen.D+'Wall_HI.FHT'); b=Boundary.from_voltra_files(*fs)
h0,h1,m=239,441,6; t=np.arange(h0,h1+1e-9,1/m); ip=lambda x: np.interp(t,np.arange(b.n),x)
bc=Boundary(ip(b.T_out),ip(b.T_in),ip(b.h_out),ip(b.h_in),dt=3600/m)
mo,pm=gen.wall(nm); s=V.solver(mo); s.run(bc); sp=Solver(pm); sp.run(bc,nsteps=len(t))
p=SIM_POS_VOLTRA_ORDER[0]
pd.DataFrame({'t_h':t-h0,'Ti':bc.T_in,'To':bc.T_out,'Tp':sp.series('surf')[:len(t)],'Tj':s.series(f'surf_{p}')[:len(t)]}).to_csv('/home/user/seoyoon/시정수_보정_정리/결과_논문그림/자료/그림3_계단응답_Ψ0.748벽_10분간격.csv',index=False)
print('done',len(t))
