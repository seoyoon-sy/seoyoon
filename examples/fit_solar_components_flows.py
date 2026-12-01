"""VOLTRA 실외 열류를 일사 성분별 응답으로 회귀 (CLAUDE.md 8.85, 진단용. 맞춘 계수는 모델에 쓰지 않음)."""
import sys; sys.path.insert(0,"/home/user/seoyoon"); sys.path.insert(0,"/home/user/seoyoon/examples")
import numpy as np
from diagnose_solar_flows import *
from hbcalc.solar import sun_position, sky_view_factor
h=np.arange(N)%24
def mk():
    return Boundary.from_voltra_files(*(R(f) for f in ("wall_TO.FTE","Wall_TI_2.FTE","Wall_HO.FHT","Wall_HI.FHT","Wall_IG2.FSG","Wall_ID2.FSD")),diffuse_obstruction=True)
b=mk(); alt,az=sun_position(N,b.lat,b.lon,b.tz); a,z=np.degrees(alt),np.degrees(az)
Gh=np.maximum(b.G,0); Dh=np.minimum(np.maximum(b.D,0),Gh); bl=a<=5
ci=np.cos(alt)*np.cos(az-np.radians(-90)); Ib=np.where(bl,0,(Gh-Dh)/np.maximum(np.sin(alt),1e-3))
dn=1+np.arange(N)//24; E0h=1367*(1+0.033*np.cos(np.radians(360*dn/365)))*np.maximum(np.sin(alt),1e-3)
Kb=np.clip(np.where(alt>0,(Gh-Dh)/E0h,0),0,1); sun=(~bl)&(ci>0)&(Gh-Dh>0); svf=sky_view_factor(-90,90,b.obstacles)
rb=np.maximum(ci,0)/np.maximum(np.sin(alt),1e-3)
comp={"직달":Ib*np.maximum(ci,0),"햇빛면 Kb*rb*D":np.where(sun,Dh*svf*Kb*rb,0),"햇빛면 (1-Kb)D":np.where(sun,Dh*svf*(1-Kb),0),
      "그늘면 D":np.where(sun,0,Dh*svf),"지면반사":0.2*Gh*0.5}
print("Kb 범위(햇빛면)",Kb[sun].min(),Kb[sun].max(),"rb 9시 평균",rb[(h==9)&sun].mean())
for k in ("A_EPS100","C_partition250"):
    kw=CASES[k]; a_=read_report(R("voltra_results",f"{k}.txt"))[1]; V=a_[:N,2]-a_[:N,1]
    m=build_tjunction(replace(try3_spec(snap_mm=1),**kw))
    b=mk(); b.irradiance=lambda:np.zeros(N); s=Solver(m); s.run(b,nsteps=N); q0=s.zone_node_flows()[1][:N].sum(1)
    X=[]
    for nm,c in comp.items():
        b=mk(); b.irradiance=lambda c=c:c; s=Solver(m); s.run(b,nsteps=N); X.append(s.zone_node_flows()[1][:N].sum(1)-q0)
    X=np.stack(X,1); c,*_=np.linalg.lstsq(X,V-q0,rcond=None)
    r=V-q0-X@c
    print(k,"맞춘 계수:",{n:round(v,3) for n,v in zip(comp,c)},"잔차 MAE %.2f 최대 %.1f"%(abs(r).mean(),abs(r).max()))
    print("  Muneer 기대: 직달 1, Kb*rb 1, (1-Kb) TF햇빛 ~0.5~0.8, 그늘 TF 0.356, 반사 1 | 등방 기대: 직달 1, Kb*rb 0.5, (1-Kb) 0.5, 그늘 0.5, 반사 1")
    print("  시각별 잔차"," ".join(f"{i}:{r[h==i].mean():+.1f}" for i in range(8,19)))
