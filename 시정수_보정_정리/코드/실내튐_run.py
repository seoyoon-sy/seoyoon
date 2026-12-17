"""실내 계단 응답(검증 데이터 아님, 학습 벽의 물리 특성 확인용). 외기 0 ℃ 일정, 일사 0, 외기 열전달 일정. 실내 13 ℃(240 h) → 20 ℃."""
import sys; sys.argv=['x']; sys.path.insert(0,'/tmp/claude-0/s/676462878000/scratchpad/g')
import gen, numpy as np, pandas as pd, multiprocessing as mp
from hbcalc import Solver, Boundary
import hbvariant as V
from hbcalc.validate import SIM_POS_VOLTRA_ORDER
O='/tmp/claude-0/s/676462878000/scratchpad/g/step/'
def run(a):
    nm,ti=a; m,pm=gen.wall(nm); fs=(O+'TO0.FTE',O+ti,O+'HOc.FHT',gen.D+'Wall_HI.FHT',O+'G0.FSG',O+'D0.FSD')
    s=V.solver(m); s.run(V.bc(*fs,solar_shift_h=0.0))
    T=np.array([s.series(f'surf_{p}')[:744] for p in SIM_POS_VOLTRA_ORDER]).T
    sp=Solver(pm); sp.run(Boundary.from_voltra_files(*fs,solar_shift_h=0.0),nsteps=744)
    return (nm,ti),dict(T=T,Tp=sp.series('surf')[:744].copy(),Tin=np.asarray(s.bc.T_in)[:744].copy(),Tout=np.asarray(s.bc.T_out)[:744].copy())
if __name__=='__main__':
    W=sys.argv[1:] if False else None
    import zoo
    pick=['단열재 조정 0.01+결로 방지 단열재 11.2','단열재 조정 나등급(0.04)','결로 방지 단열재 0.009','단열재 조정 0.06+결로 방지 단열재 0.0001']
    jobs=[(w,'TIstep.FTE') for w in pick]
    with mp.Pool(4) as p: res=dict(p.map(run,jobs))
    pd.to_pickle(res,O+'step4.pkl'); print('done')
