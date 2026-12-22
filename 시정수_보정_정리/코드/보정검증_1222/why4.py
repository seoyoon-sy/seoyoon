import os; os.environ['HB_VARIANT']='3d'
import sys; sys.argv=['x']; G='/tmp/claude-0/s/676462878000/scratchpad/g/'; sys.path[:0]=[G+'bchk',G+'../emu/examples',G]
import gen, numpy as np
from hbcalc import Boundary, Solver
P=G+'bchk/tmp/'; import glob
cand=glob.glob(G+'bchk/**/fix_0.FTE',recursive=True); print(cand); D=os.path.dirname(cand[0])+'/'
fs=[D+f'fix_{i}.{t}' for i,t in enumerate(('FTE','FTE','FHT','FHT','FSG','FSD'))]
s='결로 방지 단열재 1.6'; m,pm=gen.wall(s)
def B(hc=None,sun=True,Gs=1.0,h_in=None):
    b=Boundary.from_voltra_files(*fs,solar_shift_h=0.0,day0=1)
    if hc is not None: b.h_out=np.full(b.n,hc)
    if h_in is not None: b.h_in=np.full(b.n,h_in)
    if not sun: b.G=b.G*0; b.D=b.D*0
    return b
def run(b): sp=Solver(pm); sp.run(b,nsteps=1416); return sp.series('surf')[:1416].copy(),sp
b=B(); I=b.irradiance(); h=np.asarray(b.h_out); To=np.asarray(b.T_out)
t,sp=run(b); print('흡수 면적/바깥 면적 (z별)',{z:float(np.sum(sp.sol_A[z])) for z in sp.zone_ids}); 
import inspect
for nm,kw in (('실제 h',{}),('h 16.032 일정',dict(hc=16.032)),('h 평균(두 달) 일정',dict(hc=float(h.mean())))):
    a=run(B(**kw))[0]; n=run(B(sun=False,**kw))[0]; d=a-n; print(nm,'햇빛으로 오른 비열교부 온도 1월',d[48:744].mean().round(4),'2월',d[744:].mean().round(4))
print('I/h 평균',(I/h)[:744].mean().round(3),(I/16.032)[:744].mean().round(3),'| 해 있을 때 I 가중 h',(I*h)[:744].sum()/I[:744].sum(),(I*h)[744:].sum()/I[744:].sum(),'| 밤 h',h[:744][I[:744]==0].mean().round(2),h[744:][I[744:]==0].mean().round(2))
# 바깥 1 ℃ 정상상태 반응
x=[]
for To_ in (0.,10.):
    b=B(hc=16.032,sun=False,h_in=float(np.mean(B().h_in))); b.T_out=np.full(b.n,To_); x.append(run(b)[0][-1])
print('바깥 1 ℃당 비열교부 온도',(x[1]-x[0])/10,'-> 햇빛 예측(0.9·I/16.032) 1월',(x[1]-x[0])/10*0.9*(I[48:744]/16.032).mean(),'2월',(x[1]-x[0])/10*0.9*(I[744:]/16.032).mean())
