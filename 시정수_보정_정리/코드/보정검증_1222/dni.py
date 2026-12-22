"""입력한 전일사, 확산일사에서 거꾸로 구한 법선 직달일사 = (G-D)/sin(태양고도). 대기권 밖 값(약 1,400 W/m2)보다 크면 물리적으로 불가능."""
import os; os.environ['HB_VARIANT']='3d'
import sys; G='/tmp/claude-0/s/676462878000/scratchpad/g/'; sys.path.insert(0,G+'../emu/examples')
from common import *
import gen, inspect
from hbcalc import Boundary, solar
P=O+'feb/'
bJ=Boundary.from_voltra_files(gen.D+'wall_TO.FTE',gen.TIF[20],gen.D+'Wall_HO.FHT',gen.D+'Wall_HI.FHT',gen.D+'Wall_IG2.FSG',gen.D+'Wall_ID2.FSD',solar_shift_h=0.0)
bF=Boundary.from_voltra_files(*[P+f'rule_{i}.{t}' for i,t in enumerate(('FTE','FTE','FHT','FHT','FSG','FSD'))],solar_shift_h=0.0,day0=22)
def alt(day0,n,sh): return np.degrees(solar.sun_position(n,bJ.lat,bJ.lon,bJ.tz,shift=sh,day0=day0)[0])
for nm,b,d0,sl in (('1월',bJ,1,slice(0,744)),('2월',bF,22,slice(240,912))):
    GG,DD=np.asarray(b.G)[sl],np.asarray(b.D)[sl]; ir=b.irradiance()[sl]
    for sh in (0.0,0.5):
        a=alt(d0,sl.stop,sh)[sl]; dn=np.where((GG-DD>1),(GG-DD)/np.sin(np.radians(np.maximum(a,0.5))),0); h=np.arange(len(a))%24
        print(nm,'태양 위치 시각 +',sh,'h | 법선 직달 1,000 초과',int((dn>1000).sum()),'1,400 초과',int((dn>1400).sum()),'| 8, 9, 10시 평균 고도',[a[h==k].mean().round(1) for k in (8,9,10)],'8, 9, 10시 평균 법선 직달',[dn[h==k].mean().round(0) for k in (8,9,10)],'11~14시',dn[(h>=11)&(h<=14)].mean().round(0))
    h=np.arange(len(ir))%24; print(nm,'동쪽 벽 하루 일사 kWh/m2: 8시',(ir[h==8].mean()/1000).round(2),'9시',(ir[h==9].mean()/1000).round(2),'나머지',(ir[(h!=8)&(h!=9)].sum()/len(ir)*24/1000).round(2))
