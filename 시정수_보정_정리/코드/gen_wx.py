"""다른 날씨 검증용(검증 전용): rev=날짜 순서 뒤집기, perm=날짜 순서 무작위(시드 0), amp=외기 편차 1.5배(일사 그대로). 실내 20 ℃, 2D 모사기."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
import gen, numpy as np, pandas as pd, multiprocessing as mp
D=gen.D; G=gen.G
ORD={'rev':np.arange(31)[::-1],'perm':np.random.RandomState(0).permutation(31)}
def make(fn,kind):
    L=open(D+fn,encoding='utf-8').read().splitlines(); tag=fn.split('.')[-1]
    ix=[i for i,l in enumerate(L) if l.replace('"','').split()[:1]==[tag]]
    vals=[L[i] for i in ix]
    if kind in ORD: vals=[vals[d*24+h] for d in ORD[kind] for h in range(24)]
    elif kind=='amp' and tag=='FTE':
        x=np.array([float(v.split()[1]) for v in vals]); x=x.mean()+1.5*(x-x.mean()); vals=[f'FTE\t{a:.3f}' for a in x]
    for i,v in zip(ix,vals): L[i]=v
    out=G+f'wx_{kind}_{fn}'; open(out,'w').write('\n'.join(L)+'\n'); return out
K=['rev','perm','amp']
FS={k:(make('wall_TO.FTE',k),gen.TIF[20],make('Wall_HO.FHT',k),D+'Wall_HI.FHT',make('Wall_IG2.FSG',k),make('Wall_ID2.FSD',k)) for k in K}
from hbcalc import Solver, Boundary
import hbvariant as V
from hbcalc.validate import SIM_POS_VOLTRA_ORDER
def run(a):
    nm,k=a; m,pm=gen.wall(nm); fs=FS[k]
    s=V.solver(m); s.run(V.bc(*fs,solar_shift_h=0.0))
    T=np.array([s.series(f'surf_{p}')[:744] for p in SIM_POS_VOLTRA_ORDER]).T
    sp=Solver(pm); sp.run(Boundary.from_voltra_files(*fs,solar_shift_h=0.0),nsteps=744)
    return (nm,k),dict(T=T,Tp=sp.series('surf')[:744].copy(),Tin=np.asarray(s.bc.T_in)[:744].copy(),Tout=np.asarray(s.bc.T_out)[:744].copy())
if __name__=='__main__':
    src=open(D+'테스트_비난방까지.py',encoding='utf-8').read(); ns={}
    exec(src[src.index('DEPTHS = '):src.index('MODEL_NAMES =')],ns)
    W=ns['TRAIN_SHEETS']+[a for a,b in ns['TEST_CASES'] if a!='Model A']
    with mp.Pool(2) as p: res=dict(p.map(run,[(nm,k) for k in K for nm in W]))
    pd.to_pickle(res,G+'emu_wx.pkl'); print('done',len(res))
