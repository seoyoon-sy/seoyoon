import os; os.environ['HB_VARIANT']='3d'
import sys; sys.argv=['x']; G='/tmp/claude-0/s/676462878000/scratchpad/g/'; sys.path[:0]=[G+'../emu/examples',G]
import numpy as np, pandas as pd, openpyxl
import gen
from hbcalc import solar
R='/home/user/seoyoon/'; F2=R+'시정수_보정_정리/결과_외기조건/2월_입력파일/'
def rd(p,t): return np.array([float(l.split()[1]) for l in open(p,encoding='utf-8',errors='replace').read().splitlines() if l.replace('"','').split()[:1]==[t]])
w=openpyxl.load_workbook('/root/.claude/uploads/9f124fab-4a87-5124-9cee-bdee16135aa0/d25d49a7-incheon_20260101_20260131.xlsx',read_only=True,data_only=True)
X={}
for n,k in (('인천_1월',744),('인천_2월',672)): r=list(w[n].iter_rows(values_only=True)); X[n]=pd.DataFrame(r[1:k+1],columns=[str(c) if c else f'_{i}' for i,c in enumerate(r[0])])
g1,d1=rd(R+'Wall_IG2.FSG','FSG')[:744],rd(R+'Wall_ID2.FSD','FSD')[:744]; g2,d2=rd(F2+'Wall_IG2_Feb.FSG','FSG'),rd(F2+'Wall_ID2_Feb.FSD','FSD')
k1=pd.to_numeric(X['인천_1월']['GHI(W/m2)']).fillna(0).values; k2=pd.to_numeric(X['인천_2월']['GHI(W/m2)']).fillna(0).values
print(w.sheetnames, X['인천_1월'].columns.tolist())
for n,g,k in (('1월',g1,k1),('2월',g2,k2)):
    print(n,'전일사 = 기상청 값?',{f'h{s:+d}시 기록':round(float(np.abs(g[2:-2]-np.roll(k,-s)[2:-2]).max()),2) for s in (-1,0,1)},'월 합 kWh/m2 파일/기상청',(g.sum()/1000).round(2),(k.sum()/1000).round(2))
S=1367.0
def geo(n,day0,sh):
    a=np.degrees(solar.sun_position(n,37.477,126.624,9,shift=sh,day0=day0)[0]); dn=day0+np.arange(n)//24; return a,S*(1+0.033*np.cos(2*np.pi*dn/365))*np.sin(np.radians(np.maximum(a,0)))
def reindl(kt,sa):
    f=np.where(kt<=0.3,1.02-0.254*kt+0.0123*sa,np.where(kt<0.78,1.4-1.749*kt+0.177*sa,0.486*kt-0.182*sa)); lo=np.where(kt<=0.3,0,np.where(kt<0.78,0.1,0.1)); hi=np.where(kt<=0.3,1.0,np.where(kt<0.78,0.97,1.0)); return np.clip(f,lo,hi)
def erbs(kt): return np.where(kt<=0.22,1-0.09*kt,np.where(kt<=0.8,0.9511-0.1604*kt+4.388*kt**2-16.638*kt**3+12.336*kt**4,0.165))
for n,g,d,d0 in (('1월',g1,d1,1),('2월',g2,d2,32)):
    fr=d/np.maximum(g,1e-9)
    for sh in (-0.5,0,0.5,1.0):
        a,e=geo(len(g),d0,sh); m=(g>50)&(a>8); kt=g[m]/e[m]; sa=np.sin(np.radians(a[m])); er=fr[m]-reindl(kt,sa); eb=fr[m]-erbs(kt); print(n,'태양시각',sh,'시간 수',m.sum(),'kt>1',int((kt>1).sum()),'| Reindl와 확산비율 차이 평균절대',np.abs(er).mean().round(3),'중앙값',np.median(np.abs(er)).round(3),'| Erbs',np.abs(eb).mean().round(3))
    a,e=geo(len(g),d0,0.5); m=(g>50)&(a>8); kt=g/np.maximum(e,1); b=pd.cut(pd.Series(kt[m]),[0,.2,.3,.4,.5,.6,.7,.8,1.2]); print(n,'맑은 정도별 확산비율 평균',pd.Series(fr[m]).groupby(b.values,observed=False).agg(['mean','count']).round(2).T.to_string())
    print(n,'확산이 전일사보다 큰 시간',int((d>g+0.1).sum()))
for n,g,d in (('1월',g1,d1),('2월',g2,d2)):
    D=np.array([(g[i*24:i*24+24].sum()/1000,d[i*24:i*24+24].sum()/1000) for i in range(len(g)//24)]); print(n,'날마다 전일사/확산비율',[(round(x,1),round(y/max(x,.01),2)) for x,y in D])
