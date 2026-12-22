"""VOLTRA가 태양 위치를 어느 시각으로 잡는지: 비열교부(일반벽)만 태양 시각을 바꿔 계산하고 1월 VOLTRA 비열교부 온도와 비교."""
import os; os.environ['HB_VARIANT']='3d'
import sys; G='/tmp/claude-0/s/676462878000/scratchpad/g/'; sys.path.insert(0,G+'../emu/examples')
from common import *
import gen, time
from hbcalc import Boundary, Solver
f=(gen.D+'wall_TO.FTE',gen.TIF[20],gen.D+'Wall_HO.FHT',gen.D+'Wall_HI.FHT',gen.D+'Wall_IG2.FSG',gen.D+'Wall_ID2.FSD')
for s in ('단열재 조정 라등급(0.06)','결로 방지 단열재 1.6'):
    pm=gen.wall(s)[1]; v=VD['normal'][s]['Tp']; r=[]
    for sh in (-1.0,-0.5,-0.25,0.0,0.25,0.5,1.0):
        sp=Solver(pm); sp.run(Boundary.from_voltra_files(*f,solar_shift_h=sh),nsteps=744); e=sp.series('surf')[72:744]-v[72:744]; r.append((sh,round(float(np.sqrt((e**2).mean())),4),round(float(e.mean()),4)))
    print(s,'VOLTRA 표면온도 흔들림 SD',v[72:].std().round(3),'| (태양 시각, RMSE ℃, 평균 차이 ℃)',r,flush=True)
