"""Muneer 확산 모델로 TRY3 4케이스 3D 744시간 표면온도 (CLAUDE.md 8.85)."""
import os,sys,pickle; sys.path.insert(0,"/home/user/seoyoon"); sys.path.insert(0,"/home/user/seoyoon/examples")
os.environ["HB_VARIANT"]="3d"
import numpy as np, hbvariant as HV
from hbcalc.validate import SIM_POS_VOLTRA_ORDER, parse_sheet, night_mask
from hbcalc.presets import try3_voltra_mesh_model, try3_excel_strip_props
R="/home/user/seoyoon"; N=744
cache=pickle.load(open(R+"/results/3d/_abs_cache.pkl","rb"))
keys=[k for k in cache if k[0]=="난방"]
pick=[k for k in keys if any(s in k[1] for s in ("결로 방지 단열재 1.6","결로 방지 단열재 0.0001","결로 방지 단열재 10","결로 방지 단열재 0.04"))][:4]
def job(key):
    nm=key[1]; eps,xps=parse_sheet(nm); lam={"EPS":eps or 0.032}
    if xps is not None: lam["XPS"]=xps
    r,c=try3_excel_strip_props(xps); m=try3_voltra_mesh_model(lam).with_properties(rho={"XPS":r},cp={"XPS":c})
    b=HV.bc(*(f"{R}/{f}" for f in ("wall_TO.FTE","Wall_TI.FTE","Wall_HO.FHT","Wall_HI.FHT","Wall_IG2.FSG","Wall_ID2.FSD")),diffuse_model="muneer")
    s=HV.solver(m); s.run(b); return key,np.array([s.series(f"surf_{p}")[:N] for p in SIM_POS_VOLTRA_ORDER])
from multiprocessing import Pool
nm_=night_mask(N); h=np.arange(N)%24; day=(h>=8)&(h<=17)
with Pool(4) as p:
    for key,M in p.imap_unordered(job,pick):
        d=cache[key]; Vv=d["V_surf"]
        for lab,X in (("등방(현재)",d["M_surf_0.0"]),("Muneer",M)):
            e=X-Vv
            print(key[1][:30],lab,"야간 MAE %.4f 최대 %.3f | 0mm 편향 %+.4f | 낮 MAE %.4f 최대 %.3f | ΔTs오차 %+.4f"%(abs(e[:,nm_]).mean(),abs(e[:,nm_]).max(),e[0,nm_].mean(),abs(e[:,day]).mean(),abs(e[:,day]).max(),(e[-1,nm_]-e[0,nm_]).mean()),flush=True)
