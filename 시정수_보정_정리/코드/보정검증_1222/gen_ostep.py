"""바깥계단_지연_PREREG 1: 실내 20 ℃, 바깥 0 -> 10 ℃ 계단. 이어서 돌리기 가능."""
import os; os.environ['HB_VARIANT']='3d'
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[v]='1'
import sys; sys.argv=['x']; G='/tmp/claude-0/s/676462878000/scratchpad/g/'; sys.path[:0]=[G+'bchk',G+'../emu/examples',G]
import gen, numpy as np, pandas as pd, multiprocessing as mp, hashlib, time
from hbcalc import Boundary, Solver
from hbcalc.validate import SIM_POS_VOLTRA_ORDER
V=gen.V; S=G+'step/'; D=gen.D; P=G+'bchk/ostep/'; os.makedirs(P,exist_ok=True)
L=open(S+'TO0.FTE',encoding='utf-8').read().splitlines(); ix=[i for i,l in enumerate(L) if l.replace('"','').split()[:1]==['FTE']]
for k,i in enumerate(ix): L[i]=f'FTE\t{0.0 if k<240 else 10.0:.3f}'
open(P+'TOstep.FTE','w').write('\n'.join(L)+'\n'); FS=(P+'TOstep.FTE',gen.TIF[20],S+'HOc.FHT',D+'Wall_HI.FHT',S+'G0.FSG',S+'D0.FSD')
pf=lambda s:P+hashlib.md5(s.encode()).hexdigest()[:12]+'.pkl'
def job(s):
    t=time.time(); m,pm=gen.wall(s); q=V.solver(m); q.run(V.bc(*FS,solar_shift_h=0.0)); sp=Solver(pm); b=Boundary.from_voltra_files(*FS,solar_shift_h=0.0); sp.run(b,nsteps=744)
    pd.to_pickle((s,dict(T=np.array([q.series(f'surf_{p}')[:744] for p in SIM_POS_VOLTRA_ORDER]).T,Tp=sp.series('surf')[:744].copy(),Tin=np.asarray(q.bc.T_in)[:744].copy(),Tout=np.asarray(q.bc.T_out)[:744].copy())),pf(s)); print(s,round(time.time()-t),flush=True)
if __name__=='__main__':
    from zoo import TRAIN
    W=[s for s in TRAIN if not os.path.exists(pf(s))]
    with mp.Pool(4) as p: list(p.imap_unordered(job,W,chunksize=1))
    pd.to_pickle(dict(pd.read_pickle(pf(s)) for s in TRAIN),G+'bchk/emu3d_ostep.pkl'); print('done',flush=True)
