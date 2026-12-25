"""보정계수 그림용 온도장(벽 0.01+5, 3D 모사기). 고른 규칙: (외기) 밤 시각 가운데 지금 외기온이 0.1 ℃ 이내로 같고 VOLTRA ΔTs 차이가 가장 큰 두 시각, (실내) 10→20 ℃ 계단 0, 10, 96 h 뒤.
표면온도 12점과 일반 벽체 온도를 VOLTRA와 비교해 저장한다. 새 분석이 아니라 이미 확정한 결과를 보여 주는 그림이다."""
import os; os.environ['HB_VARIANT']='3d'
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[v]='1'
import sys; k=sys.argv[1]; sys.argv=['x']; G='/tmp/claude-0/s/676462878000/scratchpad/g/'; sys.path[:0]=[G,G+'../emu/examples']
import gen, numpy as np, pandas as pd, time
from hbcalc.validate import SIM_POS_VOLTRA_ORDER as POS
V=gen.V; assert V.IS3D; S=G+'step/'; s='단열재 조정 0.01+결로 방지 단열재 5'; t0=time.time()
fs={'step':(S+'TO0.FTE',S+'TIstep10.FTE',S+'HOc.FHT',gen.D+'Wall_HI.FHT',S+'G0.FSG',S+'D0.FSD'),'jan':gen.files(gen.TIF[20])}[k]; hrs={'step':(239,249,335),'jan':(171,522)}[k]
m,_=gen.wall(s); q=V.solver(m); q.run(V.bc(*fs,solar_shift_h=0.0),nsteps=max(hrs)+1,store='all'); q=q._s
F={}
for h in hrs:
    A=np.full(q.idx.shape,np.nan); ok=q.idx>=0; A[ok]=q.T_all[h,q.mid_plane*q.N+q.idx[ok]]; F[h]=A
surf=np.array([q.series(f'surf_{p}') for p in POS]).T
pd.to_pickle(dict(F=F,xe=m.xe*1000,ye=m.ye*1000,cid=m.cid,mats={i:v.name for i,v in m.materials.items()},surf=surf,Tin=np.asarray(q.bc.T_in)[:max(hrs)+1],Tout=np.asarray(q.bc.T_out)[:max(hrs)+1]),G+f'bchk/coef_field_{k}.pkl'); print(k,'끝',round(time.time()-t0),'초',{h:(round(float(np.nanmin(v)),1),round(float(np.nanmax(v)),1)) for h,v in F.items()})
