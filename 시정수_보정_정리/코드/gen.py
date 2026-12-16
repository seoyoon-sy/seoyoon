"""모사기(hbcalc 2D, 현재 기본 voltra 방식, 볼트라 격자, 일사 보정 0)로 실내온도 고정 데이터 생성.
열교부 12개 깊이 = 접합부 모델, 비열교부 = 평면 벽체 모델(같은 경계조건 파일 세트로 각각 계산)."""
import os, sys, numpy as np, pandas as pd, multiprocessing as mp
from dataclasses import replace
ROOT='/tmp/claude-0/s/676462878000/scratchpad/emu'; D='/home/user/seoyoon/'; G='/tmp/claude-0/s/676462878000/scratchpad/g/'
sys.path.insert(0,ROOT); sys.path.insert(0,ROOT+'/examples')
import hbvariant as V
from hbcalc import Boundary, Solver
from hbcalc.planar import planar_model
from hbcalc.presets import TRY3_MATERIALS, try3_voltra_mesh_model, try3_excel_strip_props
from hbcalc.validate import SIM_POS_VOLTRA_ORDER, parse_sheet
LEVELS=[18,19,19.5,20,20.5,21,22]
hdr=[l for l in open(D+'Wall_TI.FTE',encoding='utf-8').read().splitlines() if l.strip() and not l.startswith('FTE')][:4]
TIF={}
for x in LEVELS:
    TIF[x]=G+f'TI_const_{x:g}.FTE'; open(TIF[x],'w').write('\n'.join(hdr+[f'FTE\t{x:g}']*744)+'\n')
TIF['nh']=D+'Wall_TI_2.FTE'
# 선형성 확인용 외기 이동 파일
to=[l for l in open(D+'wall_TO.FTE',encoding='utf-8').read().splitlines()]
for d in (-2,2):
    out=[]
    for l in to:
        p=l.replace('"','').split()
        out.append(f'FTE\t{float(p[1])+d:.2f}' if p[:1]==['FTE'] else l)
    open(G+f'TO_shift{d:+d}.FTE','w').write('\n'.join(out)+'\n')
def files(ti,tofile=D+'wall_TO.FTE'): return (tofile,ti,D+'Wall_HO.FHT',D+'Wall_HI.FHT',D+'Wall_IG2.FSG',D+'Wall_ID2.FSD')
def wall(nm):
    eps,xps=parse_sheet(nm); e=eps if eps is not None else 0.032
    lam={"EPS":e}
    if xps is not None: lam["XPS"]=xps
    r,c=try3_excel_strip_props(xps)
    m=try3_voltra_mesh_model(lam).with_properties(rho={"XPS":r},cp={"XPS":c})
    mats=dict(TRY3_MATERIALS); mats['EPS']=replace(mats['EPS'],lam=e)
    pm=planar_model([('concrete',200),('EPS',180),('0.5B cement block',90),('gypsum',10)],mats,hrb=5.25)
    return m,pm
def run(args):
    nm,key,ti,tofile=args
    m,pm=wall(nm); fs=files(ti,tofile)
    s=V.solver(m); s.run(V.bc(*fs,solar_shift_h=0.0))
    T=np.array([s.series(f'surf_{p}')[:744] for p in SIM_POS_VOLTRA_ORDER]).T
    sp=Solver(pm); bcp=Boundary.from_voltra_files(*fs,solar_shift_h=0.0); sp.run(bcp,nsteps=744)
    return (nm,key),dict(T=T,Tp=sp.series('surf')[:744].copy(),Tin=np.asarray(s.bc.T_in)[:744].copy(),Tout=np.asarray(s.bc.T_out)[:744].copy())
if __name__=='__main__':
    src=open(D+'테스트_비난방까지.py',encoding='utf-8').read(); ns={}
    exec(src[src.index('DEPTHS = '):src.index('MODEL_NAMES =')],ns)
    TRAIN=ns['TRAIN_SHEETS']; TEST=[a for a,b in ns['TEST_CASES']]
    jobs=[(nm,x,TIF[x],D+'wall_TO.FTE') for nm in TRAIN+[t for t in TEST if t!='Model A'] for x in LEVELS]
    jobs+=[(nm,'nh',TIF['nh'],D+'wall_TO.FTE') for nm in TRAIN]                      # 모사기 검증 전용
    W74='단열재 조정 0.01+결로 방지 단열재 7.4'
    jobs+=[(W74,f'to{d:+d}',TIF[20],G+f'TO_shift{d:+d}.FTE') for d in (-2,2)]          # 선형성 확인 전용
    with mp.Pool(4) as p: res=dict(p.map(run,jobs,chunksize=2))
    pd.to_pickle(res,G+'emu_all.pkl'); print(len(res),'runs')
