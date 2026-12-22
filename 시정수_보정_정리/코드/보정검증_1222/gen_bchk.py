"""β_민감도_벽별_열용량_PREREG 계산: 독립 9벽 계단, 밀도 x0.8/x1.2 비난방, 밀도 x0.5/0.8/1.2/2 계단 (3D 모사기). 이어서 돌리기 가능."""
import os; os.environ['HB_VARIANT']='3d'
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[v]='1'
import sys; sys.argv=['x']; G='/tmp/claude-0/s/676462878000/scratchpad/g/'; sys.path.insert(0,G); sys.path.insert(0,G+'../emu/examples')
import gen, numpy as np, pandas as pd, multiprocessing as mp, time, hashlib
from hbcalc import Boundary, Solver
from hbcalc.validate import SIM_POS_VOLTRA_ORDER
V=gen.V; assert V.IS3D
O=G+'bchk/'; P=O+'part/'; S=G+'step/'
def files(kind):
    if kind=='step': return (S+'TO0.FTE',S+'TIstep10.FTE',S+'HOc.FHT',gen.D+'Wall_HI.FHT',S+'G0.FSG',S+'D0.FSD')
    return gen.files(gen.TIF['nh'])
def scaled(m,f): return m if f==1 else m.with_properties(rho={mt.name:mt.rho*f for mt in m.materials.values()})
def pf(k): return P+hashlib.md5(repr(k).encode()).hexdigest()[:12]+'.pkl'
def job(k):
    nm,kind,f=k; t=time.time(); m,pm=gen.wall(nm); m=scaled(m,f); pm=scaled(pm,f); fs=files(kind)
    s=V.solver(m); s.run(V.bc(*fs,solar_shift_h=0.0))
    T=np.array([s.series(f'surf_{p}')[:744] for p in SIM_POS_VOLTRA_ORDER]).T
    sp=Solver(pm); sp.run(Boundary.from_voltra_files(*fs,solar_shift_h=0.0),nsteps=744)
    pd.to_pickle((k,dict(T=T,Tp=sp.series('surf')[:744].copy(),Tin=np.asarray(s.bc.T_in)[:744].copy(),Tout=np.asarray(s.bc.T_out)[:744].copy())),pf(k))
    print(k,round(time.time()-t),flush=True)
def jobs():
    src=open(gen.D+'테스트_비난방까지.py',encoding='utf-8').read(); ns={}
    exec(src[src.index('DEPTHS = '):src.index('MODEL_NAMES =')],ns)
    TR=ns['TRAIN_SHEETS']; TE=[a for a,b in ns['TEST_CASES'] if a!='Model A']; assert len(TR)==30 and len(TE)==9
    J=[(TR[0],'step',1)]                                   # 기존 결과와 같은지 확인용
    J+=[(w,'step',1) for w in TE]+[(w,'nh',f) for f in (0.8,1.2) for w in TR]+[(w,'step',f) for f in (0.8,1.2,0.5,2) for w in TR]
    return J
if __name__=='__main__':
    J=jobs(); L=[k for k in J if not os.path.exists(pf(k))]; print('남은 작업',len(L),'/',len(J),flush=True)
    with mp.Pool(4) as p: list(p.imap_unordered(job,L,chunksize=1))
    res=dict(pd.read_pickle(pf(k)) for k in J); assert len(res)==len(J)
    pd.to_pickle(res,O+'emu3d_bchk.pkl'); print('done',len(res),flush=True)
