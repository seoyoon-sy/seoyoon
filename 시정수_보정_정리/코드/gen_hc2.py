"""도면 τ 시험용 층별 열용량 변형(검증 전용): 콘크리트만 x0.5/x2, 실내 쪽(0.5B 블록, 석고)만 x0.5/x2. 열전도율 그대로, 실내 20 ℃."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
import gen, numpy as np, pandas as pd, multiprocessing as mp
import hbvariant as V
from hbcalc import Boundary, Solver
from hbcalc.validate import SIM_POS_VOLTRA_ORDER
GR={'conc':['concrete'],'inner':['0.5B cement block','gypsum']}
VAR=[(g,f) for g in GR for f in (0.5,2)]
def scaled(m,g,f): return m.with_properties(rho={mt.name:mt.rho*f for mt in m.materials.values() if mt.name in GR[g]})
def run(a):
    nm,(g,f)=a; m,pm=gen.wall(nm); m=scaled(m,g,f); pm=scaled(pm,g,f); fs=gen.files(gen.TIF[20])
    s=V.solver(m); s.run(V.bc(*fs,solar_shift_h=0.0))
    T=np.array([s.series(f'surf_{p}')[:744] for p in SIM_POS_VOLTRA_ORDER]).T
    sp=Solver(pm); sp.run(Boundary.from_voltra_files(*fs,solar_shift_h=0.0),nsteps=744)
    return (nm,f'{g}{f:g}'),dict(T=T,Tp=sp.series('surf')[:744].copy(),Tin=np.asarray(s.bc.T_in)[:744].copy(),Tout=np.asarray(s.bc.T_out)[:744].copy())
if __name__=='__main__':
    src=open(gen.D+'테스트_비난방까지.py',encoding='utf-8').read(); ns={}
    exec(src[src.index('DEPTHS = '):src.index('MODEL_NAMES =')],ns)
    W=ns['TRAIN_SHEETS']+[a for a,b in ns['TEST_CASES'] if a!='Model A']
    m,pm=gen.wall(W[0]); print({v.name:v.rho for v in scaled(m,'inner',2).materials.values()},{v.name:v.rho for v in scaled(pm,'conc',2).materials.values()},flush=True)
    with mp.Pool(4) as p: res=dict(p.map(run,[(nm,v) for v in VAR for nm in W],chunksize=2))
    pd.to_pickle(res,gen.G+'emu_hc2.pkl'); print('done',len(res))
