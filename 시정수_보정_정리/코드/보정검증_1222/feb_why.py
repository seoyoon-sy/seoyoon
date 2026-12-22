import os; os.environ['HB_VARIANT']='3d'
import sys; G='/tmp/claude-0/s/676462878000/scratchpad/g/'; sys.path.insert(0,G+'../emu/examples')
from common import *

import gen
from hbcalc import Boundary
z=pd.read_pickle(O+'an_feb.pkl'); FB=pd.read_pickle(O+'emu3d_feb.pkl'); J=I[:27]; P=O+'feb/'
bJ=Boundary.from_voltra_files(gen.D+'wall_TO.FTE',gen.TIF[20],gen.D+'Wall_HO.FHT',gen.D+'Wall_HI.FHT',gen.D+'Wall_IG2.FSG',gen.D+'Wall_ID2.FSD',solar_shift_h=0.0)
f=lambda k:[P+f'{k}_{i}.{t}' for i,t in enumerate(('FTE','FTE','FHT','FHT','FSG','FSD'))]
bF=Boundary.from_voltra_files(*f('rule'),solar_shift_h=0.0,day0=22)
iJ=bJ.irradiance()[:744]; iF=bF.irradiance()[240:912]
gh=lambda p,t:np.array([float(l.split()[1]) for l in open(p,encoding='utf-8',errors='replace').read().splitlines() if l.replace('"','').split()[:1]==[t]])
R='/home/user/seoyoon/'; GJ=gh(R+'Wall_IG2.FSG','FSG')[:744]; GF=gh(R+'시정수_보정_정리/결과_외기조건/2월_입력파일/Wall_IG2_Feb.FSG','FSG')
DJ=gh(R+'Wall_ID2.FSD','FSD')[:744]; DF=gh(R+'시정수_보정_정리/결과_외기조건/2월_입력파일/Wall_ID2_Feb.FSD','FSD')
for n,i,g,d,D in (('1월',iJ,GJ,DJ,31),('2월',iF,GF,DF,28)): print(n,'벽면 일사 하루 합 kWh/m2',(i.sum()/D/1000).round(2),'수평 전일사 하루 합 (파일 단위)',(g.sum()/D/1000).round(3),'확산',(d.sum()/D/1000).round(3),'벽면 최대',i.max().round(0),'최대 시각별 평균',np.round([i[h::24].mean() for h in range(24)],0).tolist())
ho=lambda b,s:b.h_out[s].mean() if hasattr(b,'h_out') else None
print([a for a in dir(bJ) if not a.startswith('_')][:30])
s='단열재 조정 0.01+결로 방지 단열재 7.4'; r=RT[s]
def ratio(c,E,II): dT=c['Tin'][II]-c['Tout'][II]; q=(c['Tp']-c['T'][:,r])[II]; return (q/dT).mean(1),(q/(c['Tin'][II]-E[II])).mean(1),((c['Tin']-c['Tp'])[II]/(c['Tin'][II]-E[II])).mean(1)
JO=VD['normal'][s]['Tout']; ALL=np.r_[JO,FB[(s,'rule')]['Tout']]; E=emaf(ALL,TAU)
a=ratio(VD['normal'][s],E[:744],I); b=ratio(FB[(s,'rule')],E[744:],J)
print('1월 비율(보정 전/후/일반벽)',[x.mean().round(4) for x in a],'2월',[x.mean().round(4) for x in b])
print('1월 말 밤들 보정 후',a[1][-5:].round(3),'2월 초',b[1][:5].round(3)); print('2월 밤별 보정 후',b[1].round(3))
day=lambda i,n:np.array([i[max(0,x[0]-18):x[0]].sum()/1000 for x in n]); sJ,sF=day(iJ,I),day(iF,J)
print('그날 벽면 일사 1월',sJ.mean().round(2),sJ.min().round(2),sJ.max().round(2),'2월',sF.mean().round(2),sF.min().round(2),sF.max().round(2)); print('2월 밤별 일사',sF.round(1))
print('보정 후 비율과 그날 일사 상관: 1월',np.corrcoef(sJ,a[1])[0,1].round(2),'2월',np.corrcoef(sF,b[1])[0,1].round(2),'합쳐서',np.corrcoef(np.r_[sJ,sF],np.r_[a[1],b[1]])[0,1].round(2))
