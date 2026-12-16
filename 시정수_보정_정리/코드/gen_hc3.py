"""열용량 시험(검증 전용): 모든 재료 밀도 x0.8/x0.9/x1.1/x1.2, 열전도율 그대로, 실내 20 ℃ 고정, 같은 날씨. 2D 모사기."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
import gen, numpy as np, pandas as pd, multiprocessing as mp
import hbvariant as V
from hbcalc import Boundary, Solver
from hbcalc.validate import SIM_POS_VOLTRA_ORDER
F=[0.8,0.9,1.1,1.2]
def scaled(m,f): return m.with_properties(rho={mt.name:mt.rho*f for mt in m.materials.values()})
def run(a):
    nm,f=a; m,pm=gen.wall(nm); m=scaled(m,f); pm=scaled(pm,f); fs=gen.files(gen.TIF[20])
    s=V.solver(m); s.run(V.bc(*fs,solar_shift_h=0.0))
    T=np.array([s.series(f'surf_{p}')[:744] for p in SIM_POS_VOLTRA_ORDER]).T
    sp=Solver(pm); sp.run(Boundary.from_voltra_files(*fs,solar_shift_h=0.0),nsteps=744)
    return (nm,f),dict(T=T,Tp=sp.series('surf')[:744].copy(),Tin=np.asarray(s.bc.T_in)[:744].copy(),Tout=np.asarray(s.bc.T_out)[:744].copy())
if __name__=='__main__':
    src=open(gen.D+'테스트_비난방까지.py',encoding='utf-8').read(); ns={}
    exec(src[src.index('DEPTHS = '):src.index('MODEL_NAMES =')],ns)
    W=ns['TRAIN_SHEETS']+[a for a,b in ns['TEST_CASES'] if a!='Model A']
    m,pm=gen.wall(W[0]); print({k:v.rho for k,v in scaled(m,2).materials.items()},{k:v.rho for k,v in scaled(pm,2).materials.items()})
    with mp.Pool(4) as p: res=dict(p.map(run,[(nm,f) for f in F for nm in W],chunksize=2))
    pd.to_pickle(res,gen.G+'emu_hc3.pkl'); print('done',len(res))
