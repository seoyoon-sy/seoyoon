"""엑셀 '인천_1월 입력값'의 일사와 VOLTRA가 부르는 파일의 일사가 같은지, 1월 VOLTRA 온도는 어느 쪽과 맞는지."""
import os; os.environ['HB_VARIANT']='3d'
import sys; sys.argv=['x']; G='/tmp/claude-0/s/676462878000/scratchpad/g/'; sys.path[:0]=[G+'bchk',G+'../emu/examples',G]
from common import *
import gen, openpyxl
from hbcalc import Boundary, Solver
def rd(p,t): return np.array([float(l.split()[1]) for l in open(p,encoding='utf-8',errors='replace').read().splitlines() if l.replace('"','').split()[:1]==[t]])
fg,fd=rd(gen.D+'Wall_IG2.FSG','FSG')[:744],rd(gen.D+'Wall_ID2.FSD','FSD')[:744]
w=openpyxl.load_workbook('/root/.claude/uploads/9f124fab-4a87-5124-9cee-bdee16135aa0/d25d49a7-incheon_20260101_20260131.xlsx',read_only=True,data_only=True)
r=list(w['인천_1월 입력값'].iter_rows(values_only=True)); r=[x for x in r if x and x[0]=='FTE'][:744]; ix={t:[i for i,v in enumerate(r[0]) if v==t] for t in ('FTE','FSD','FSG','FHT')}; print('열 위치',ix,'행',len(r))
col=lambda i:np.array([float(x[i+1] or 0) for x in r]); eg,ed=col(ix['FSG'][0]),col(ix['FSD'][0]); et=col(0); hh=[col(i) for i in ix['FHT']]
print('외기 최대 차이',np.abs(et-rd(gen.D+'wall_TO.FTE','FTE')[:744]).max(),'실외 대류',np.abs(hh[0]-rd(gen.D+'Wall_HO.FHT','FHT')[:744]).max().round(3),'실내 대류',np.abs(hh[1]-rd(gen.D+'Wall_HI.FHT','FHT')[:744]).max().round(3) if len(hh)>1 else '')
print('전일사: 최대 차이',np.abs(eg-fg).max().round(2),'월 합',eg.sum().round(0),fg.sum().round(0)); print('확산일사: 최대 차이',np.abs(ed-fd).max().round(1),'다른 시간 수(1 W/m2 초과)',int((np.abs(ed-fd)>1).sum()),'월 합 엑셀/파일',ed.sum().round(0),fd.sum().round(0),'비율',(ed.sum()/eg.sum()).round(3),(fd.sum()/fg.sum()).round(3))
print('1월 1일 8~17시 엑셀 확산',ed[8:18].round(0),'파일 확산',fd[8:18].round(0),'전일사',fg[8:18].round(0)); h=np.arange(744)%24
print('시각 이동해서 비교',{k:np.abs(np.roll(ed,k)-fd)[5:-5].max().round(1) for k in (-2,-1,0,1,2)})
f=[gen.D+'wall_TO.FTE',gen.TIF[20],gen.D+'Wall_HO.FHT',gen.D+'Wall_HI.FHT',gen.D+'Wall_IG2.FSG',gen.D+'Wall_ID2.FSD']; b=Boundary.from_voltra_files(*f,solar_shift_h=0.0); n=len(np.asarray(b.D))
def put(a,v): a=np.asarray(a).copy(); a[:744]=v; return a
import dataclasses
Z={'파일 일사':b,'엑셀 일사':dataclasses.replace(b,G=put(b.G,eg),D=put(b.D,ed)),'일사 0':dataclasses.replace(b,G=np.zeros(n),D=np.zeros(n))}
for s in ('단열재 조정 라등급(0.06)','결로 방지 단열재 1.6'):
    pm=gen.wall(s)[1]; v=VD['normal'][s]['Tp']
    for k,x in Z.items(): sp=Solver(pm); sp.run(x,nsteps=744); e=sp.series('surf')[72:744]-v[72:744]; print(s,'|',k,'| 1월 VOLTRA 비열교부 온도와 RMSE ℃',np.sqrt((e**2).mean()).round(4),'평균 차이',e.mean().round(4),'| 동쪽 벽 하루 일사',(x.irradiance()[:744].sum()/31000).round(2),flush=True)
